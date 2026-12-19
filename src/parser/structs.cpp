#include "parser/internal.h"

namespace mslc {

// The alignment the fields from "from" on need as they are written: each type's, raised by the alignas on a field,
// on an alternative or on the union.
static uint64_t naturalAlignment(const std::vector<StructField>& fields, size_t from, const TranslationUnit& unit) {
	uint64_t natural = 1;
	for (size_t i = from; i < fields.size(); ++i) {
		const StructField& field = fields[i];
		natural = std::max({ natural, alignofType(field.type, unit), uint64_t(field.alignment),
			uint64_t(field.alternativeAlignment), uint64_t(field.unionAlignment) });
	}
	return natural;
}

// The "__attribute__((...))" lists at the current token. aligned is lowered. Six names that Apple (metalfe-32023.864)
// accepts with no effect on a struct, a member, a variable, a typedef and an enum are dropped, each with the
// arguments Apple takes for it. Any other name is refused: Apple ignores one it does not know with a warning, but
// it knows a few hundred names, many of which it refuses or gives a meaning in one of these positions.
uint32_t Parser::parseGnuAlignedList() {
	uint32_t result = 0;
	while (atKeyword("__attribute__") && lookahead().kind == TokenKind::LParen) {
		advance();
		expect(TokenKind::LParen, "to open the attribute list");
		expect(TokenKind::LParen, "to open the attribute list");
		// An empty attribute between commas is accepted, as in Apple: "(( , aligned(4) ))".
		for (bool first = true; !at(TokenKind::RParen); first = false) {
			if (!first) {
				expect(TokenKind::Comma, "between attributes");
			}
			if (at(TokenKind::Comma) || at(TokenKind::RParen)) {
				continue;
			}
			if (kind() != TokenKind::Identifier) {
				throw CompileError("expected an attribute name, found " + std::string(tokenKindName(kind())));
			}
			std::string name(advance().text);
			if (name.size() > 4 && name.compare(0, 2, "__") == 0 && name.compare(name.size() - 2, 2, "__") == 0) {
				name = name.substr(2, name.size() - 4);
			}
			// The arguments, when there are any: the number of string literals, or SIZE_MAX for anything else.
			const bool parenthesised = at(TokenKind::LParen);
			size_t strings = 0;
			if (name == "aligned") {
				if (parenthesised && lookahead().kind == TokenKind::RParen) {
					advance();
					advance();
					result = std::max(result, 16u);
				} else {
					result = std::max(result, parenthesised ? parseAlignmentOperand("aligned") : 16u);
				}
				continue;
			}
			if (parenthesised) {
				const size_t from = _position + 1;
				skipBalanced(TokenKind::LParen, TokenKind::RParen);
				for (size_t i = from; i + 1 < _position && strings != SIZE_MAX; ++i) {
					const bool separator = (i - from) % 2 == 1;
					if (_tokens[i].kind != (separator ? TokenKind::Comma : TokenKind::StringLiteral)) {
						strings = SIZE_MAX;
					} else if (!separator) {
						++strings;
					}
				}
				if (strings != SIZE_MAX && _position - 1 - from != (strings ? 2 * strings - 1 : 0)) {
					strings = SIZE_MAX;
				}
			}
			if (name == "unused" || name == "used" || name == "noreturn" || name == "const") {
				if (strings != 0) {
					throw CompileError("'" + name + "' attribute takes no arguments");
				}
			} else if (name == "deprecated") {
				if (strings == SIZE_MAX || strings > 2) {
					throw CompileError("'deprecated' attribute requires a string");
				}
			} else if (name == "visibility") {
				if (strings != 1) {
					throw CompileError(strings == SIZE_MAX ? "'visibility' attribute requires a string"
						: "'visibility' attribute takes one argument");
				}
			} else if (name == "packed") {
				throw CompileError("packed would put members at offsets that are not a multiple of their size, which a SPIR-V "
					"buffer layout cannot express (spirv-val refuses it)");
			} else {
				throw CompileError("the attribute \"" + name + "\" is not lowered; aligned is, and unused, used, deprecated, "
					"visibility, noreturn and const are dropped");
			}
		}
		expect(TokenKind::RParen, "to close the attribute");
		expect(TokenKind::RParen, "to close the attribute list");
	}
	return result;
}

// What follows "struct" in a definition, ahead of its name: alignas and __attribute__((aligned)), in any order,
// or nothing. A standard attribute in their place is not lowered, and is refused rather than dropped.
Parser::StructHead Parser::parseAlignmentSpecifiers() {
	StructHead head;
	for (;;) {
		if (atKeyword("alignas") && lookahead().kind == TokenKind::LParen) {
			head.requested = std::max(head.requested.value_or(0), *parseAlignasList());
		} else if (atKeyword("__attribute__") && lookahead().kind == TokenKind::LParen) {
			head.aligned = std::max(head.aligned, parseGnuAlignedList());
		} else {
			return head;
		}
	}
}

Parser::StructHead Parser::parseStructHeadAlignment() {
	const StructHead head = parseAlignmentSpecifiers();
	if (at(TokenKind::LBracket) && lookahead().kind == TokenKind::LBracket) {
		throw CompileError("an attribute between \"struct\" and the name of a struct is not lowered; for alignment "
			"write alignas(N) there");
	}
	return head;
}

// Apple compares the alignment a declaration asks for (its alignas, raised by its aligned attribute) with what the
// earlier ones asked for (every alignas and aligned of the tag), but only once some declaration had an alignas.
// A class template declaration whose alignas or aligned depends on a parameter takes no part: clang merges nothing
// into it and nothing out of it (mergeAlignedAttrs returns at a dependent alignment), so the declarations after it
// start over. Only the rule that an alignas after the definition needs an alignment on the definition reads it.
uint32_t Parser::noteTagDeclaration(const std::string& tag, std::optional<uint32_t> requested, uint32_t aligned,
	bool isDefinition, bool dependent) {
	TagAlignment& state = _tagAlignments[tag];
	// A second definition is the redefinition error's to report.
	if (!(isDefinition && state.defined)) {
		const std::string onDefinition = "'alignas' must be specified on definition if it is specified on any "
			"declaration of \"" + tag + "\"";
		if (!isDefinition && requested && state.defined && !state.definitionAligned) {
			throw CompileError(onDefinition);
		}
		if (dependent) {
			state.given = false;
			state.effective = 0;
			state.attribute = 0;
		} else {
			if (isDefinition && !requested && state.given) {
				throw CompileError(onDefinition);
			}
			if (requested && state.given) {
				const uint32_t effective = std::max(*requested, aligned);
				// An ignored or zero alignas on a definition after a real one counts as 1, as in Apple.
				const bool differs = (isDefinition && effective == 0 && state.effective != 0)
					|| (effective != 0 && state.effective != 0 && effective != state.effective);
				if (differs) {
					throw CompileError("redeclaration of \"" + tag + "\" has different alignment requirement ("
						+ std::to_string(effective ? effective : 1) + " vs " + std::to_string(state.effective) + ")");
				}
			}
			state.effective = std::max({ state.effective, requested.value_or(0), aligned });
			state.given = state.given || requested.has_value();
		}
	}
	if (!dependent) {
		state.attribute = std::max(state.attribute, aligned);
	}
	if (isDefinition && !state.defined) {
		state.defined = true;
		state.definitionAligned = dependent || requested.has_value() || state.attribute != 0;
	}
	return state.attribute;
}

void Parser::noteTagKind(const std::string& tag, bool isUnion) {
	if (_tagIsUnion.emplace(tag, isUnion).first->second != isUnion) {
		throw CompileError("use of \"" + tag + "\" with tag type that does not match previous declaration");
	}
}

StructDecl Parser::parseStructDeclaration(bool isUnion) {
	StructDecl decl;
	decl.isUnion = isUnion;

	const StructHead head = parseStructHeadAlignment();
	decl.alignment = head.requested.value_or(0);
	if (kind() != TokenKind::Identifier) {
		throw CompileError("expected a struct name, found " + std::string(tokenKindName(kind())));
	}

	decl.name = qualify(std::string(advance().text));
	noteTagKind(decl.name, isUnion);
	if ((head.requested || head.aligned) && !at(TokenKind::LBrace) && !at(TokenKind::Colon)) {
		throw CompileError("alignas on the declaration of \"" + decl.name + "\" without a body; it goes on the definition");
	}
	parseStructBody(decl, noteTagDeclaration(decl.name, head.requested, head.aligned, true));
	match(TokenKind::Semicolon);

	return decl;
}

// From the base list to the closing brace. A typedef reads the declarator after
// that brace, so the semicolon is the caller's.
void Parser::parseStructBody(StructDecl& decl, uint32_t headAligned) {
	const StructDecl* const enclosing = _structBody;
	_structBody = &decl;
	struct Restore {
		const StructDecl*& slot;
		const StructDecl* value;
		~Restore() { slot = value; }
	} restore { _structBody, enclosing };
	if (at(TokenKind::Colon)) {
		// Inheritance is not part of the subset; consume the base list so the
		// error names something useful rather than a stray colon.
		advance();
		if (!atKeyword("public") && !atKeyword("private") && !atKeyword("protected")) {
			throw CompileError("struct inheritance is not supported (in \"" + decl.name + "\")");
		}
		advance();
		advance();
	}

	expect(TokenKind::LBrace, "to open a struct body");

	// Holds the bare names of the member types, once there is one, so the fields after it can spell them.
	std::optional<LocalScope> memberScope;
	if (decl.isUnion) {
		parseUnionMembers(decl, memberScope);
	}
	while (!at(TokenKind::RBrace) && !at(TokenKind::EndOfFile)) {
		parseStructItem(decl, memberScope);
	}

	expect(TokenKind::RBrace, "to close a struct body");
	if (atKeyword("alignas") && lookahead().kind == TokenKind::LParen) {
		throw CompileError("alignas after the closing brace of \"" + decl.name + "\"; write it after \"struct\"");
	}
	const uint32_t suffixAligned = parseGnuAlignedList();
	if (decl.alignment) {
		checkMinimumAlignment(decl.alignment, naturalAlignment(decl.fields, 0, _unit), "the struct \"" + decl.name + "\"");
	}
	decl.alignment = std::max({ decl.alignment, headAligned, suffixAligned });
}

// One member declaration of a struct body: a member type, a function, an anonymous union, or fields.
// memberScope holds the bare names of the member types, once there is one, so the fields after it can spell them.
void Parser::parseStructItem(StructDecl& decl, std::optional<LocalScope>& memberScope) {
	// A leading alignas applies to every declarator of a field declaration, and to nothing else.
	const std::optional<uint32_t> leading = parseAlignasList();
	const std::string misplaced = "alignas on something that is not a data member of \"" + decl.name + "\"";
	if (leading && (atAnonymousAggregate() || atStructMemberType() || atKeyword("template"))) {
		throw CompileError(misplaced);
	}
	if (atAnonymousAggregate()) {
		parseAnonymousAggregate(decl, memberScope, false);
		return;
	}
	if (atStructMemberType()) {
		if (!memberScope) {
			memberScope.emplace(*this);
		}
		parseStructMemberType(decl);
		return;
	}
	if (parseStructFunction(decl)) {
		if (leading) {
			throw CompileError(misplaced);
		}
		return;
	}

	// "float x, y;" : each declarator after the first starts from the type
	// before the first one's stars, and has its own attributes.
	Type base;
	// A texture or sampler member is lowered as a thread pointer only: a struct of them is a set of names for
	// descriptors, resolved while compiling (see the emitter's resource structs).
	const Type shared = parseType(true, false, &base);
	for (bool first = true;; first = false) {
		StructField field;
		field.type = shared;
		if (!first) {
			field.type = base;
			parseDeclaratorStars(field.type);
		}
		// "float(a);" declares a, as it does in a function.
		if (atParenthesizedDeclarator()) {
			field.name = parseDeclaratorName();
		} else {
			expectFieldName(field.name);
		}
		if (field.name == "alignas" && at(TokenKind::LParen)) {
			throw CompileError("alignas between the type and the name of a member of \"" + decl.name
				+ "\"; write it before the type, or after the name and before any array length");
		}
		if (leading && field.type.isStatic) {
			throw CompileError(misplaced);
		}
		if (field.type.isStatic) {
			throw CompileError("a static data member is not supported (\"" + field.name + "\" in \""
				+ decl.name + "\")");
		}
		if (at(TokenKind::LParen)) {
			throw CompileError("a member function is not lowered yet (\"" + field.name + "\" in \"" + decl.name + "\")");
		}
		if (field.name == "operator") {
			throw CompileError("an operator overload is not lowered (in \"" + decl.name + "\")");
		}
		if (field.type.isPointer && (!first || at(TokenKind::Comma))) {
			throw CompileError("a pointer member (\"" + field.name + "\" in \"" + decl.name + "\") declared "
				"with several declarators is not lowered yet; declare each on its own line");
		}

		const std::optional<uint32_t> trailing = at(TokenKind::LParen) ? std::nullopt : parseAlignasList();
		field.alignment = std::max(leading.value_or(0), trailing.value_or(0));
		uint32_t gnuAligned = parseGnuAlignedList();

		// The brackets before the name, as in "float[2] a;", are not C++, and
		// would otherwise be joined or dropped by the suffix read below.
		if (field.type.arrayLength && !field.type.isStdArray && !base.arrayLength) {
			throw CompileError("the array member \"" + field.name + "\" of \"" + decl.name
				+ "\" puts its length before the name; write the length after it, as in float a[2]");
		}
		if (field.type.isStdArray && !field.type.isPointer && at(TokenKind::LBracket)
			&& lookahead().kind != TokenKind::LBracket) {
			throw CompileError("the member \"" + field.name + "\" of \"" + decl.name
				+ "\" is an array of array<T, N>, which is not lowered");
		}
		if (field.type.isStdArray && field.type.isPointer) {
			throw CompileError("the member \"" + field.name + "\" of \"" + decl.name
				+ "\" is a pointer to array<T, N>, which is not lowered");
		}
		if (field.type.isStdArray ? false : parseArrayDimensions(field.type)) {
			throw CompileError("the array member \"" + field.name + "\" of \"" + decl.name
				+ "\" needs a length: a member cannot be an array of unknown size");
		}

		// An attribute list and an array suffix both open with a bracket, but an
		// attribute list opens with two, which is what tells them apart.
		const bool arrayBeforeAttributes = field.type.arrayLength.has_value();
		if (at(TokenKind::LBracket) && lookahead().kind == TokenKind::LBracket) {
			field.attributes = parseFieldAttributes();
			// Apple's grammar puts the length of a [[clip_distance]] array after the attribute and
			// refuses "float c[2] [[clip_distance]]" ("attribute cannot be applied to types").
			if (arrayBeforeAttributes && field.attributes.clipDistance) {
				throw CompileError("the array member \"" + field.name + "\" of \"" + decl.name
					+ "\" has [[clip_distance]] after its length; write the length after the attribute, "
					"as float " + field.name + " [[clip_distance]] [N]");
			}
			if (!arrayBeforeAttributes && parseArrayDimensions(field.type)) {
				throw CompileError("the array member \"" + field.name + "\" of \"" + decl.name
					+ "\" needs a length: a member cannot be an array of unknown size");
			}
		}
		gnuAligned = std::max(gnuAligned, parseGnuAlignedList());
		if (atKeyword("alignas") && lookahead().kind == TokenKind::LParen) {
			throw CompileError("alignas after the array length or the attributes of \"" + field.name + "\" in \""
				+ decl.name + "\"; write it before the type, or after the name and before any array length");
		}
		if (field.alignment) {
			checkMinimumAlignment(field.alignment, alignofType(field.type, _unit), "the member \"" + field.name + "\"");
		}
		field.alignment = std::max(field.alignment, gnuAligned);
		// A member of an aligned typedef or enum starts on that alignment, as one with its own aligned does.
		if (field.type.aligned && !field.type.isPointer) {
			Type plain = field.type;
			plain.aligned = 0;
			if (sizeofType(plain, _unit) != sizeofType(field.type, _unit)) {
				throw CompileError("the array member \"" + field.name + "\" of \"" + decl.name + "\" has elements of a "
					"type aligned to " + std::to_string(field.type.aligned) + " whose total size is not a multiple of "
					"it; Apple pads such an array, which is not lowered");
			}
			field.alignment = std::max(field.alignment, field.type.aligned);
		}
		decl.fields.push_back(std::move(field));
		if (!match(TokenKind::Comma)) {
			break;
		}
	}

	match(TokenKind::Semicolon);
}

// "[__extension__] union { ... };" or "struct { ... };" in a struct body, without a declarator.
bool Parser::atAnonymousAggregate() const {
	const size_t keyword = atKeyword("__extension__") ? 1 : 0;
	return (lookahead(keyword).kind == TokenKind::Identifier
		&& (lookahead(keyword).text == "union" || lookahead(keyword).text == "struct"))
		&& lookahead(keyword + 1 + alignasTokensAhead(keyword + 1)).kind == TokenKind::LBrace;
}

// An anonymous union's members become the struct's own fields, laid out over one another (see StructField). Each
// declaration, or each anonymous struct, in the union is one alternative. An anonymous struct outside a union, a
// union nested in a union, and a union with a declarator or a tag are not lowered.
void Parser::parseAnonymousAggregate(StructDecl& decl, std::optional<LocalScope>& memberScope, bool inUnion) {
	matchIdentifier("__extension__");
	const bool isUnion = current().text == "union";
	advance();
	const StructHead head = parseStructHeadAlignment();
	const size_t first = decl.fields.size();
	advance();
	if (!isUnion && !inUnion) {
		throw CompileError("an anonymous struct in the body of \"" + decl.name + "\" is not lowered; only an anonymous "
			"struct inside an anonymous union is");
	}
	if (isUnion) {
		parseUnionMembers(decl, memberScope);
	}
	while (!at(TokenKind::RBrace) && !at(TokenKind::EndOfFile)) {
		parseStructItem(decl, memberScope);
	}
	expect(TokenKind::RBrace, "to close a union body");
	// An aligned before or after the body raises as an alignas does, and is not held to the natural alignment.
	const uint32_t aligned = std::max(head.aligned, parseGnuAlignedList());
	if (head.requested || aligned) {
		if (decl.fields.size() == first) {
			throw CompileError("alignas on an empty anonymous " + std::string(isUnion ? "union" : "struct") + " in \""
				+ decl.name + "\"");
		}
		if (head.requested) {
			checkMinimumAlignment(*head.requested, naturalAlignment(decl.fields, first, _unit),
				isUnion ? "the anonymous union" : "the anonymous struct");
		}
		for (size_t i = first; i < decl.fields.size(); ++i) {
			(isUnion ? decl.fields[i].unionAlignment : decl.fields[i].alternativeAlignment)
				= std::max(head.requested.value_or(0), aligned);
		}
	}
	if (kind() == TokenKind::Identifier) {
		throw CompileError("a union member with a declarator (\"" + std::string(current().text) + "\" in \"" + decl.name
			+ "\") is not lowered; only an anonymous union is");
	}
	expect(TokenKind::Semicolon, "after a union in a struct body");
}

// The members of a union, up to its closing brace: fields of decl laid out over one another, each declaration or
// anonymous struct being one alternative. The union is an anonymous one, or the whole body of "union U {...}".
void Parser::parseUnionMembers(StructDecl& decl, std::optional<LocalScope>& memberScope) {
	const uint32_t id = ++decl.unionCount;
	uint32_t alternatives = 0;
	while (!at(TokenKind::RBrace) && !at(TokenKind::EndOfFile)) {
		const size_t before = decl.fields.size();
		const bool aggregate = atAnonymousAggregate();
		if (aggregate) {
			parseAnonymousAggregate(decl, memberScope, true);
		} else {
			parseStructItem(decl, memberScope);
		}
		for (size_t i = before; i < decl.fields.size(); ++i) {
			if (decl.fields[i].unionId != 0) {
				throw CompileError("a union nested in a union of \"" + decl.name + "\" is not lowered");
			}
			decl.fields[i].unionId = id;
			decl.fields[i].alternative = aggregate ? alternatives : alternatives + static_cast<uint32_t>(i - before);
		}
		alternatives += aggregate ? 1 : static_cast<uint32_t>(decl.fields.size() - before);
	}
}

// The number of tokens of the attribute that starts "offset" tokens ahead, "__attribute__((...))" or "[[...]]", or
// zero when none does.
size_t Parser::attributeTokensAhead(size_t offset) const {
	const bool gnu = lookahead(offset).kind == TokenKind::Identifier && lookahead(offset).text == "__attribute__"
		&& lookahead(offset + 1).kind == TokenKind::LParen;
	const bool standard = lookahead(offset).kind == TokenKind::LBracket && lookahead(offset + 1).kind == TokenKind::LBracket;
	if (!gnu && !standard) {
		return 0;
	}
	const TokenKind open = gnu ? TokenKind::LParen : TokenKind::LBracket;
	const TokenKind close = gnu ? TokenKind::RParen : TokenKind::RBracket;
	int depth = 0;
	for (size_t i = offset + (gnu ? 1 : 0); lookahead(i).kind != TokenKind::EndOfFile; ++i) {
		depth += lookahead(i).kind == open ? 1 : lookahead(i).kind == close ? -1 : 0;
		if (depth == 0) {
			return i + 1 - offset;
		}
	}
	return 0;
}

// "struct S s;" in a body: the keyword, the tag of a struct defined earlier, and a declarator. "struct S {" and
// "struct S;" define or declare a tag, and are not locals.
bool Parser::atElaboratedStructLocal() {
	if (!atTagKeyword() || (lookahead().kind != TokenKind::Identifier && lookahead().kind != TokenKind::ColonColon)) {
		return false;
	}
	const size_t saved = _position;
	advance();
	size_t tokens = 0;
	const std::string tag = peekResolved(tokens);
	const TokenKind after = lookahead(tokens).kind;
	_position = saved;
	return _unit.findStruct(tag) != nullptr
		&& (after == TokenKind::Identifier || after == TokenKind::Star || after == TokenKind::Ampersand);
}

bool Parser::atLocalTagDeclaration() const {
	if (!atTagKeyword()) {
		return false;
	}
	const size_t name = 1 + alignasTokensAhead(1);
	return lookahead(name).kind == TokenKind::LBrace || (lookahead(name).kind == TokenKind::Identifier
		&& (lookahead(name + 1).kind == TokenKind::LBrace || lookahead(name + 1).kind == TokenKind::Semicolon));
}

// A struct or union declared in a block. It is one of the unit's, under a key no source spells, and the block binds
// its name to the key as it does for an alias, so the name leaves scope with the block and hides an outer one.
// "struct F;" binds the name to a key no struct has: a new incomplete type. Returns the type when declarators
// follow the body, "struct L {...} a, b;".
std::optional<Type> Parser::parseLocalTag() {
	const bool isUnion = advance().text == "union";
	const StructHead head = parseStructHeadAlignment();
	const std::string spelled = kind() == TokenKind::Identifier ? std::string(advance().text) : std::string();
	const std::string key = "<local " + std::to_string(++_localTags) + ">::" + spelled;
	std::map<std::string, std::string>& names = _blocks.back().names;
	const auto bound = names.find(spelled);
	if (bound != names.end() && _typedefs.count(bound->second)) {
		throw CompileError("redefinition of \"" + spelled + "\": declared as typedef and again as struct");
	}
	if (bound != names.end() && !bound->second.empty()) {
		noteTagKind(bound->second, isUnion);
	}
	noteTagKind(key, isUnion);
	const size_t orderBefore = _functionOrder;
	if (match(TokenKind::Semicolon)) {
		if (head.requested || head.aligned) {
			throw CompileError("alignas on the declaration of \"" + spelled + "\" without a body; it goes on the definition");
		}
		names.emplace(spelled, key);
		return std::nullopt;
	}
	if (_inInstance || _frozenClasses) {
		throw CompileError("a struct defined in the body of a function template is not lowered; define \"" + spelled
			+ "\" at file scope");
	}
	if (bound != names.end() && (bound->second.empty() || _unit.findStruct(bound->second))) {
		throw CompileError("redefinition of \"" + spelled + "\" in the same scope");
	}

	StructDecl decl;
	decl.name = key;
	decl.isUnion = isUnion;
	decl.alignment = head.requested.value_or(0);
	if (!spelled.empty()) {
		names[spelled] = key;
	}
	// The block may be the body of a member function, whose own struct these describe.
	const std::string memberStruct = std::move(_memberStruct);
	const std::set<std::string>* const memberFields = _memberFields;
	std::map<std::string, bool> memberFunctions = std::move(_memberFunctions);
	std::set<std::string> memberTemplateNames = std::move(_memberTemplateNames);
	_memberStruct.clear();
	_memberFields = nullptr;
	_memberFunctions.clear();
	_memberTemplateNames.clear();
	parseStructBody(decl, head.aligned);
	if (!_pendingMemberTemplates.empty()) {
		throw CompileError("templates cannot be declared inside of a local class (\"" + spelled + "\")");
	}
	if (spelled.empty() && at(TokenKind::Semicolon)) {
		throw CompileError("an unnamed struct in a block declares nothing; give it a name or a variable");
	}
	_unit.structs.push_back(std::move(decl));
	// Its member functions are declared where the enclosing function is (the last to take an order before this
	// struct): each calls what the other can. The orders its members took are given back.
	finishStructFunctions(_unit.structs.back(), orderBefore ? orderBefore - 1 : 0);
	_functionOrder = orderBefore;
	_memberStruct = std::move(memberStruct);
	_memberFields = memberFields;
	_memberFunctions = std::move(memberFunctions);
	_memberTemplateNames = std::move(memberTemplateNames);
	if (match(TokenKind::Semicolon)) {
		return std::nullopt;
	}
	Type type;
	type.namedType = key;
	return type;
}

bool Parser::atStructMemberType() const {
	if (atKeyword("typedef") || atKeyword("using")) {
		return true;
	}
	// "enum E x;" is a field of an enum type; only a body declares the enum.
	return atKeyword("enum") && (lookahead().kind == TokenKind::LBrace
		|| (lookahead().kind == TokenKind::Identifier && lookahead(2).kind == TokenKind::LBrace));
}

// "typedef T N;", "using N = T;" or "enum [E] { ... };" in a struct body. The names are the struct's own, declared
// as "Struct::N" (where "Struct::N" in an expression or a type finds them) and bound to "N" in the scope that is open.
void Parser::parseStructMemberType(StructDecl& decl) {
	if (decl.name.empty()) {
		throw CompileError("a typedef, using declaration or enum in the body of an unnamed struct is not lowered");
	}
	const std::string prefix = decl.name + "::";
	std::vector<std::pair<std::string, std::string>>& names = _memberTypeNames[decl.name];
	const auto bind = [&](const std::string& key) {
		const std::string bare = key.substr(prefix.size());
		_blocks.back().names[bare] = key;
		names.emplace_back(bare, key);
	};
	if (atKeyword("enum")) {
		bool hadBody = false;
		const std::string tag = parseEnumDeclaration(hadBody, decl.name);
		expect(TokenKind::Semicolon, ("after an enum in the body of \"" + decl.name
			+ "\"; a field declared with it is not supported").c_str());
		if (!tag.empty()) {
			bind(tag);
		}
		for (auto constant = _enumConstants.lower_bound(prefix);
			constant != _enumConstants.end() && constant->first.compare(0, prefix.size(), prefix) == 0; ++constant) {
			if (constant->first.find("::", prefix.size()) == std::string::npos && constant->first != tag) {
				bind(constant->first);
			}
		}
		return;
	}
	const bool alias = atKeyword("using");
	advance();
	std::string name;
	Type target;
	if (alias) {
		if (kind() != TokenKind::Identifier || lookahead().kind != TokenKind::Assign) {
			throw CompileError("expected \"name = type\" after \"using\" in the body of \"" + decl.name + "\"");
		}
		name = std::string(advance().text);
		advance();
		target = parseAliasTarget();
	} else {
		target = parseAliasTarget();
		if (target.isPointer) {
			throw CompileError("a typedef of a pointer type is not supported");
		}
		name = parseTypedefDeclarator(target);
	}
	expect(TokenKind::Semicolon, "after a type alias in a struct body");
	registerTypedef(prefix + name, target);
	bind(prefix + name);
}

// The member types of a struct, by their bare names, in the innermost scope.
void Parser::bindMemberTypes(const std::string& structName) {
	if (const auto found = _memberTypeNames.find(structName); found != _memberTypeNames.end()) {
		for (const auto& [bare, key]: found->second) {
			_blocks.back().names[bare] = key;
		}
	}
}

// "template <...> R f(...) const {...}" in a struct body. Like a member function it is read once the struct
// is complete, but as a function template: its tokens are kept, and a call that selects it has it read with
// its arguments bound, the object being a first parameter called this (see parseInstance).
void Parser::parseMemberTemplate(StructDecl& decl) {
	const std::string quoted = "\"" + decl.name + "\"";
	if (unqualifiedName(decl.name).empty()) {
		throw CompileError("a member function template of an unnamed struct is not lowered");
	}
	advance();
	if (!at(TokenKind::Less)) {
		throw CompileError("an explicit instantiation of a member template is not lowered (in " + quoted + ")");
	}
	if (lookahead().kind == TokenKind::Greater) {
		throw CompileError("an explicit specialization of a member template is not lowered (in " + quoted + ")");
	}
	FunctionTemplate declaration;
	declaration.line = line();
	const size_t headerStart = _position;
	parseTemplateHeader(declaration);
	if (atKeyword("template") || atKeyword("using") || atKeyword("struct") || atKeyword("class")
		|| atKeyword("union") || atKeyword("typedef") || atKeyword("enum")) {
		throw CompileError("a member template that is not a function is not lowered (in " + quoted + ")");
	}
	size_t ahead = 0;
	for (;;) {
		if (lookahead(ahead).kind == TokenKind::LBracket && lookahead(ahead + 1).kind == TokenKind::LBracket) {
			int depth = 0;
			while (lookahead(ahead).kind != TokenKind::EndOfFile) {
				if (lookahead(ahead).kind == TokenKind::LBracket) {
					++depth;
				} else if (lookahead(ahead).kind == TokenKind::RBracket && --depth == 0) {
					++ahead;
					break;
				}
				++ahead;
			}
			continue;
		}
		if (lookahead(ahead).kind == TokenKind::Identifier && lookahead(ahead).text == "__attribute__"
			&& lookahead(ahead + 1).kind == TokenKind::LParen) {
			++ahead;
			int depth = 0;
			while (lookahead(ahead).kind != TokenKind::EndOfFile) {
				if (lookahead(ahead).kind == TokenKind::LParen) {
					++depth;
				} else if (lookahead(ahead).kind == TokenKind::RParen && --depth == 0) {
					++ahead;
					break;
				}
				++ahead;
			}
			continue;
		}
		if (lookahead(ahead).kind != TokenKind::Identifier) {
			break;
		}
		const std::string_view word = lookahead(ahead).text;
		if (word == "static") {
			declaration.staticMember = true;
			++ahead;
			continue;
		}
		if (word == "explicit" || word == "virtual" || word == "friend") {
			throw CompileError("a member template declared " + std::string(word) + " is not lowered (in " + quoted + ")");
		}
		if (word == "inline" || word == "constexpr") {
			++ahead;
			continue;
		}
		break;
	}
	if (lookahead(ahead).kind == TokenKind::Identifier && lookahead(ahead).text == unqualifiedName(decl.name)
		&& lookahead(ahead + 1).kind == TokenKind::LParen) {
		if (declaration.staticMember) {
			throw CompileError("a constructor template cannot be static (in " + quoted + ")");
		}
		declaration.constructorMember = true;
		decl.hasConstructors = true;
	}
	const std::string name = readTemplateFunction(declaration, headerStart, true);
	if (declaration.constructorMember && !declaration.hasBody) {
		throw CompileError("constructor template \"" + decl.name + "::" + name + "\" is declared and never defined");
	}
	declaration.name = decl.name + "::" + name;
	declaration.memberOf = decl.name;
	declaration.order = declaration.bodyOrder = _functionOrder++;
	declaration.globalsBefore = _unit.globals.size();
	if (declaration.constructorMember) {
		ConstructorInfo& constructors = _constructors[decl.name];
		constructors.helper = declaration.name;
		constructors.hasTemplate = true;
		_unit.functionTemplates.insert(declaration.name);
		_pendingMemberTemplates.push_back(std::move(declaration));
		return;
	}
	if (const auto earlier = _memberFunctions.find(name);
		earlier != _memberFunctions.end() && earlier->second != declaration.staticMember) {
		throw CompileError("\"" + declaration.name + "\" is declared both static and not static, which Apple takes and mslc does not lower");
	}
	_memberFunctions[name] = declaration.staticMember;
	if (declaration.staticMember) {
		_unit.functionTemplates.insert(declaration.name);
	}
	_memberTemplateNames.insert(name);
	_pendingMemberTemplates.push_back(std::move(declaration));
}

// A member that is not a field: a constructor, a member function or a member
// that cannot be lowered. False, with nothing consumed, when the member is a
// field. A function is skipped here and parsed once the struct is complete, since
// its body may name fields declared after it and the struct's own type.
bool Parser::parseStructFunction(StructDecl& decl) {
	const std::string quoted = "\"" + decl.name + "\"";
	if (atKeyword("template")) {
		parseMemberTemplate(decl);
		return true;
	}
	if (at(TokenKind::Tilde)) {
		throw CompileError("a destructor is not supported (in " + quoted + ")");
	}

	const size_t start = _position;
	size_t ahead = 0;
	for (;;) {
		if (const size_t attribute = attributeTokensAhead(ahead)) {
			ahead += attribute;
		} else if (lookahead(ahead).kind == TokenKind::Identifier
			&& (lookahead(ahead).text == "explicit" || lookahead(ahead).text == "inline"
				|| lookahead(ahead).text == "constexpr" || lookahead(ahead).text == "static")) {
			++ahead;
		} else {
			break;
		}
	}

	const std::string unqualified = unqualifiedName(decl.name);
	bool isFunction = !unqualified.empty() && lookahead(ahead).kind == TokenKind::Identifier
		&& lookahead(ahead).text == unqualified && lookahead(ahead + 1).kind == TokenKind::LParen;
	decl.hasConstructors = decl.hasConstructors || isFunction;
	bool isStatic = false;
	for (size_t i = 0; i < ahead; ++i) {
		isStatic = isStatic || lookahead(i).text == "static";
	}
	std::string functionName;
	if (!isFunction) {
		try {
			_position = start + ahead;
			parseType();
			if (at(TokenKind::Ampersand) && lookahead().kind == TokenKind::Identifier && lookahead().text == "operator") {
				advance();
			}
			if (atKeyword("operator")) {
				if (isStatic) {
					throw CompileError("a static operator overload is not lowered (in " + quoted + ")");
				}
				if (lookahead(1).kind == TokenKind::LBracket && lookahead(2).kind == TokenKind::RBracket
					&& lookahead(3).kind == TokenKind::LParen) {
					_position += 3; functionName = "operator[]"; isFunction = true;
				} else {
					functionName = parseOperatorName(quoted, true);
					isFunction = at(TokenKind::LParen);
				}
			} else if (kind() == TokenKind::Identifier) {
				functionName = std::string(advance().text);
				isFunction = at(TokenKind::LParen);
			}
		} catch (const ClassTemplateError&) {
			throw;
		} catch (const CompileError& error) {
			if (std::string_view(error.what()).find("operator overload") != std::string_view::npos) {
				throw;
			}
		}
		_position = start;
	}
	if (!isFunction) {
		return false;
	}
	if (unqualified.empty()) {
		throw CompileError("a member function or constructor of an unnamed struct is not lowered");
	}

	size_t depth = 0;
	while (!at(TokenKind::EndOfFile)) {
		if (at(TokenKind::LParen)) {
			++depth;
		} else if (at(TokenKind::RParen) && depth > 0) {
			--depth;
		} else if (depth == 0 && at(TokenKind::Semicolon)) {
			advance();
			break;
		} else if (depth == 0 && at(TokenKind::LBrace)) {
			for (size_t open = 0; !at(TokenKind::EndOfFile); advance()) {
				open += at(TokenKind::LBrace);
				open -= at(TokenKind::RBrace);
				if (open == 0) {
					advance();
					break;
				}
			}
			break;
		}
		advance();
	}

	_pendingMembers.push_back(start);
	if (!functionName.empty()) {
		_memberFunctions[functionName] = isStatic;
	}
	return true;
}

std::string Parser::unqualifiedName(const std::string& name) {
	const size_t tail = name.rfind("::");
	return tail == std::string::npos ? name : name.substr(tail + 2);
}

void Parser::finishStructFunctions(StructDecl& decl, std::optional<size_t> order) {
	const std::vector<size_t> starts = std::move(_pendingMembers);
	_pendingMembers.clear();
	std::vector<FunctionTemplate> templates = std::move(_pendingMemberTemplates);
	_pendingMemberTemplates.clear();
	if (starts.empty() && templates.empty()) {
		return;
	}

	_memberStruct = decl.name;
	std::set<std::string> fields;
	std::vector<std::string> fieldOrder;
	for (const StructField& field: decl.fields) {
		fields.insert(field.name);
		fieldOrder.push_back(field.name);
	}

	const size_t resume = _position;
	const size_t helpersBefore = _unit.helpers.size();
	_memberFields = &fields;
	std::optional<LocalScope> memberScope;
	if (_memberTypeNames.count(decl.name)) {
		memberScope.emplace(*this);
		bindMemberTypes(decl.name);
	}
	for (const size_t start: starts) {
		parseStructMember(decl, start);
	}
	_memberFields = nullptr;
	const size_t structOrder = order ? *order : _functionOrder++;
	for (size_t i = helpersBefore; i < _unit.helpers.size(); ++i) {
		if (!_instanceHelpers.count(i)) {
			FunctionDecl& member = _unit.helpers[i];
			member.order = structOrder;
			for (Parameter& parameter: member.parameters) {
				if (parameter.hasDefault) {
					parameter.defaultOrder = structOrder;
				}
			}
		}
	}
	// A member template is read where the struct ends, with every member it can name in hand.
	if (!templates.empty()) {
		const std::shared_ptr<const void> names = captureNames();
		for (FunctionTemplate& member: templates) {
			member.order = member.bodyOrder = structOrder;
			member.names = names;
			member.memberFieldOrder = fieldOrder;
			member.memberFields = fields;
			member.memberFunctions = _memberFunctions;
			member.spellings = _spellings;
			_unit.templates.push_back(std::move(member));
		}
	}
	_memberFunctions.clear();
	_position = resume;
	const auto made = _constructors.find(decl.name);
	decl.trivialDefault = made != _constructors.end() && made->second.hasDefault;
}


// One member function or constructor, lowered to a helper function named
// "Struct::member" in the helper list. A member function takes its object by
// value as a first parameter called this; a constructor takes its own parameters,
// declares a local this, assigns its initialiser list in field order, runs its
// body and returns the object.
void Parser::parseStructMember(const StructDecl& decl, size_t start) {
	_position = start;
	const std::string tag = unqualifiedName(decl.name);
	bool isStatic = false;
	// The attributes that steer inlining are dropped, as ahead of a helper function; any other is refused.
	for (;;) {
		if (atKeyword("__attribute__") && lookahead().kind == TokenKind::LParen) {
			skipFunctionAttribute();
		} else if (at(TokenKind::LBracket) && lookahead().kind == TokenKind::LBracket) {
			skipStandardFunctionAttribute(false);
		} else if (atKeyword("explicit") || atKeyword("inline") || atKeyword("constexpr") || atKeyword("static")) {
			isStatic = isStatic || atKeyword("static");
			advance();
		} else {
			break;
		}
	}

	FunctionDecl fn;
	fn.line = line();
	Type self;
	self.namedType = decl.name;
	const bool isConstructor = atKeyword(tag.c_str()) && lookahead().kind == TokenKind::LParen;
	std::string memberName = tag;
	bool referenceReturn = false;
	if (isConstructor) {
		fn.returnType = self;
		advance();
	} else {
		fn.returnType = parseType();
		referenceReturn = at(TokenKind::Ampersand) && lookahead().kind == TokenKind::Identifier
			&& lookahead().text == "operator";
		if (referenceReturn) {
			advance();
		}
		if (atKeyword("operator") && lookahead().kind == TokenKind::LBracket) {
			advance();
			expect(TokenKind::LBracket, "after 'operator'");
			expect(TokenKind::RBracket, "after '['");
			memberName = "operator[]";
		} else if (atKeyword("operator")) {
			memberName = parseOperatorName("\"" + decl.name + "\"", true);
		} else {
			memberName = std::string(advance().text);
		}
	}
	advance();

	fn.name = decl.name + "::" + memberName;
	const std::string quoted = std::string(isConstructor ? "constructor \"" : "member function \"") + fn.name + "\"";
	if (referenceReturn) {
		takeReferenceReturn(fn, quoted);
	}
	rejectUnloweredReturn(fn.returnType, quoted);
	fn.order = _functionOrder++;
	fn.globalsBefore = _unit.globals.size();
	declareName(fn.name, "function");

	const LocalScope parameters(*this);
	if (!isStatic) {
		declareLocal("this");
	}
	if (!isStatic && !isConstructor) {
		Parameter object;
		object.type = self;
		object.name = "this";
		fn.parameters.push_back(std::move(object));
	}
	parseHelperParameters(fn, quoted);
	if (memberName == "operator[]" && fn.parameters.size() != 2) {
		throw CompileError(quoted + " must take exactly one parameter");
	}
	if (memberName.compare(0, 8, "operator") == 0 && memberName != "operator[]" && memberName != "operator()") {
		requireOperatorSignature(fn, quoted, true);
	}

	std::vector<std::pair<std::string, ExpressionPtr>> initialisers;
	if (isConstructor && match(TokenKind::Colon)) {
		do {
			if (kind() != TokenKind::Identifier) {
				throw CompileError("expected a member name in the initialiser list of " + quoted);
			}
			const std::string field(advance().text);
			if (!_memberFields->count(field)) {
				throw CompileError("\"" + field + "\" in the initialiser list of " + quoted + " is not a member");
			}
			for (const auto& done: initialisers) {
				if (done.first == field) {
					throw CompileError("the member \"" + field + "\" is initialised twice in " + quoted);
				}
			}
			if (!match(TokenKind::LParen)) {
				throw CompileError("only \"member(value)\" is lowered in the initialiser list of " + quoted);
			}
			ExpressionPtr value = parseAssignment();
			expect(TokenKind::RParen, "to close a member initialiser");
			initialisers.emplace_back(field, std::move(value));
		} while (match(TokenKind::Comma));
	}

	if (!isConstructor && !isStatic) {
		bool sawConst = false;
		AddressSpace space = AddressSpace::None;
		for (; kind() == TokenKind::Identifier; advance()) {
			const std::string_view word = current().text;
			if (word == "const") {
				if (sawConst) { throw CompileError("duplicate 'const' qualifier on " + quoted); }
				sawConst = true;
			} else if (word == "volatile") {
				throw CompileError("a volatile member function is not lowered (" + quoted + ")");
			} else if (const auto found = addressSpaceFor(word)) {
				if (space != AddressSpace::None) { throw CompileError("duplicate address-space qualifier on " + quoted); }
				if (*found != AddressSpace::Thread && *found != AddressSpace::Constant) {
					throw CompileError(quoted + " is qualified " + std::string(word) + "; only thread and constant member functions are lowered");
				}
				space = *found;
			} else { break; }
		}
		fn.parameters[0].type.isConst = sawConst;
		fn.parameters[0].type.addressSpace = space == AddressSpace::Constant ? AddressSpace::Constant : AddressSpace::Thread;
		fn.parameters[0].isReference = space == AddressSpace::Constant || !sawConst;
	}

	ConstructorInfo* constructors = isConstructor ? &_constructors[decl.name] : nullptr;
	if (match(TokenKind::Assign)) {
		if (!isConstructor || !matchIdentifier("default") || fn.parameters.size() != 0) {
			throw CompileError("only a default constructor may be \"= default\" (" + quoted + ")");
		}
		expect(TokenKind::Semicolon, "after \"= default\"");
		constructors->hasDefault = true;
		return;
	}

	if (match(TokenKind::Semicolon)) {
		if (isConstructor) {
			if (!fn.parameters.empty()) {
				throw CompileError(quoted + " is declared and never defined");
			}
			constructors->hasDefault = true;
			return;
		}
		fn.isLocal = true;
		_unit.helpers.push_back(std::move(fn));
		return;
	}

	fn.body = parseCompoundStatement(true);
	fn.isLocal = true;
	if (!isConstructor) {
		_unit.helpers.push_back(std::move(fn));
		return;
	}

	if (fn.parameters.empty() && initialisers.empty() && fn.body->children.empty()) {
		constructors->hasDefault = true;
		return;
	}
	if (constructors->hasNonTemplate) {
		throw CompileError("overloading the constructors of \"" + decl.name + "\" is not lowered yet");
	}
	constructors->hasNonTemplate = true;
	constructors->helper = fn.name;
	constructors->parameters = fn.parameters.size();

	const auto rewriteReturn = [&](const auto& self, Statement& s) -> void {
		if (s.kind == StatementKind::Return) {
			if (s.expression) {
				throw CompileError(quoted + " is a constructor and cannot return a value");
			}
			s.expression = makeIdentifier("this", s.line);
		}
		for (StatementPtr& child: s.children) { self(self, *child); }
		if (s.thenBranch) { self(self, *s.thenBranch); }
		if (s.elseBranch) { self(self, *s.elseBranch); }
		if (s.forBody) { self(self, *s.forBody); }
		if (s.whileBody) { self(self, *s.whileBody); }
		for (SwitchCase& sc: s.switchCases) {
			for (StatementPtr& child: sc.body) { self(self, *child); }
		}
		for (StatementPtr& child: s.switchPreamble) { self(self, *child); }
	};
	rewriteReturn(rewriteReturn, *fn.body);

	auto wrapper = std::make_unique<Statement>();
	wrapper->kind = StatementKind::Compound;
	wrapper->line = fn.line;
	auto object = std::make_unique<Statement>();
	object->kind = StatementKind::DeclarationStatement;
	object->line = fn.line;
	object->declaration = VariableDeclaration();
	object->declaration->type = self;
	object->declaration->name = "this";
	wrapper->children.push_back(std::move(object));
	for (const StructField& field: decl.fields) {
		for (auto& [name, value]: initialisers) {
			if (name != field.name) {
				continue;
			}
			auto assign = std::make_unique<Expression>();
			assign->kind = ExpressionKind::Assign;
			assign->line = fn.line;
			assign->left = makeThisMember(name, fn.line);
			assign->right = std::move(value);
			measure(*assign);
			auto statement = std::make_unique<Statement>();
			statement->kind = StatementKind::ExpressionStatement;
			statement->line = fn.line;
			statement->expression = std::move(assign);
			wrapper->children.push_back(std::move(statement));
		}
	}
	wrapper->children.push_back(std::move(fn.body));
	auto result = std::make_unique<Statement>();
	result->kind = StatementKind::Return;
	result->line = fn.line;
	result->expression = makeIdentifier("this", fn.line);
	wrapper->children.push_back(std::move(result));
	fn.body = std::move(wrapper);
	_unit.helpers.push_back(std::move(fn));
}

// A construction of a struct that has a constructor with something to do: the
// call of the helper that stands for it. Null for a struct with none, and for a
// default construction that has nothing to do.
ExpressionPtr Parser::constructWithConstructor(const Type& type, std::vector<ExpressionPtr>& arguments,
	size_t atLine) {

	if (type.namedType.empty() || type.isPointer || type.arrayLength) {
		return nullptr;
	}
	const auto found = _constructors.find(type.namedType);
	if (found == _constructors.end()) {
		return nullptr;
	}

	const ConstructorInfo& info = found->second;
	const bool constructs = arguments.empty()
		? (info.parameters == 0 || info.hasTemplate) && !info.helper.empty() && !info.hasDefault
		: !info.helper.empty();
	if (!constructs) {
		if (arguments.empty() && info.hasDefault) {
			return nullptr;
		}
		throw CompileError("no constructor of \"" + type.namedType + "\" takes " + std::to_string(arguments.size())
			+ " arguments");
	}

	auto call = std::make_unique<Expression>();
	call->kind = ExpressionKind::Call;
	call->line = atLine;
	call->left = makeIdentifier(info.helper, atLine);
	call->arguments = std::move(arguments);
	measure(*call);
	return call;
}

} // namespace mslc
