#include "sema/emitter.h"

namespace mslc {

std::string notAPointer(const std::string& name) {
	return "\"" + name + "\" is not a pointer, so unary '*' cannot dereference it";
}


const Binding* Emitter::arrayRootBinding(const Expression& expression, size_t& depth) const {
	depth = 0;
	const Expression* current = &expression;
	while (current->kind == ExpressionKind::Index && !current->isDereference) {
		++depth;
		current = current->left.get();
	}
	if (depth == 0 || current->kind != ExpressionKind::Identifier) {
		return nullptr;
	}
	const Binding* found = findBinding(*current);
	if (!found) {
		return nullptr;
	}
	const Binding& binding = *found;
	const bool ownStorage = isLocalStorage(binding.storageClass);
	return ownStorage && binding.isPointer && !binding.isBuffer && binding.bufferPointeeType == InvalidId
		&& binding.pointeeMsl.arrayRank() >= 2 && depth <= binding.pointeeMsl.arrayRank() ? &binding : nullptr;
}

// a[i][j] on a multi-dimensional array: one access chain with a step per index.
Id Emitter::emitLocalArrayIndex(const Expression& expression, bool asAddress) {
	size_t depth = 0;
	const Binding& binding = *arrayRootBinding(expression, depth);

	std::vector<const Expression*> indices(depth);
	const Expression* current = &expression;
	for (size_t level = depth; level-- > 0; current = current->left.get()) {
		if (current->arguments.size() != 1) {
			throw CompileError("expected exactly one index, found " + std::to_string(current->arguments.size()));
		}
		indices[level] = current->arguments[0].get();
	}

	const std::string& name = current->name;
	Type msl = binding.pointeeMsl;
	Id type = binding.pointeeType;
	std::vector<uint32_t> operands { binding.id };
	for (const Expression* index: indices) {
		if (const auto literal = literalIndex(*index); literal && *literal >= *msl.arrayLength) {
			throw CompileError("the index " + std::to_string(*literal) + " is outside the array \""
				+ name + "\" of " + std::to_string(*msl.arrayLength));
		}
		operands.push_back(stepIndex(*index, "array element"));
		msl.dropOuterDimension();
		type = _types.arrayElement(type);
	}

	if (msl.arrayLength && !msl.isStdArray) {
		throw CompileError("\"" + name + "\" indexed this far is still an array, which is not a value: "
			"index it down to an element");
	}

	const Id address = _builder.emitTyped(spirv::OpAccessChain,
		_types.pointer(binding.storageClass, type), operands);
	return asAddress ? address : loadFrom(address, type);
}

std::optional<Type> Emitter::arrayExpressionType(const Expression& expression) {
	switch (expression.kind) {
		case ExpressionKind::Identifier: {
			const auto& table = expression.fileScope ? _fileScopeBound : _bindings;
			const auto it = table.find(expression.name);
			return it != table.end() && !it->second.isBuffer && it->second.pointeeMsl.arrayLength
				? std::optional<Type>(it->second.pointeeMsl) : std::nullopt;
		}
		case ExpressionKind::Member:
			if (!arrayExpressionType(*expression.left) || expression.isArrow) {
				if (const StructDecl* decl = structOf(*expression.left)) {
					for (const StructField& f: decl->fields) {
						if (f.name == expression.memberName && f.type.arrayLength) return f.type;
					}
				}
			}
			return std::nullopt;
		case ExpressionKind::Index: {
			if (expression.left->kind == ExpressionKind::Identifier && !expression.left->fileScope) {
				const auto it = _bindings.find(expression.left->name);
				if (it != _bindings.end() && it->second.isBuffer) {
					return it->second.pointeeMsl.arrayLength ? std::optional<Type>(it->second.pointeeMsl) : std::nullopt;
				}
			}
			std::optional<Type> base = arrayExpressionType(*expression.left);
			if (base) base->dropOuterDimension();
			return base && base->arrayLength ? base : std::nullopt;
		}
		case ExpressionKind::InitList:
		case ExpressionKind::Construct:
			return expression.constructType && expression.constructType->arrayLength ? expression.constructType : std::nullopt;
		case ExpressionKind::Conditional: {
			const auto yes = arrayExpressionType(*expression.arguments[0]);
			return yes ? yes : arrayExpressionType(*expression.arguments[1]);
		}
		case ExpressionKind::Comma: return arrayExpressionType(*expression.right);
		case ExpressionKind::Call: {
			const Type* returned = nullptr;
			if (expression.left->kind == ExpressionKind::Identifier) {
				returned = returningType(expression, [](const Type& t) { return t.arrayLength && !t.isPointer ? typeName(t) : std::string(); });
			} else if (expression.left->kind == ExpressionKind::Member) {
				const StructDecl* owner = structOf(*expression.left->left);
				const auto found = owner ? _helpers.find(owner->name + "::" + expression.left->memberName) : _helpers.end();
				returned = found == _helpers.end() ? nullptr : &found->second.definition->returnType;
			}
			return returned && returned->arrayLength && !returned->isPointer ? std::optional<Type>(*returned) : std::nullopt;
		}
		default: return std::nullopt;
	}
}

const StructDecl* Emitter::indexOperatorOwner(const Expression& expression) {
	if (expression.kind != ExpressionKind::Index || expression.isDereference) return nullptr;
	if (expression.left->kind == ExpressionKind::Identifier && !expression.left->fileScope) {
		const auto it = _bindings.find(expression.left->name);
		if (it != _bindings.end() && (it->second.isBuffer || it->second.elementPointer)) return nullptr;
	}
	if (pointerForm(*expression.left)) return nullptr;
	return arrayExpressionType(*expression.left) ? nullptr : structOf(*expression.left);
}

std::optional<Type> Emitter::commonIndexOperatorReturnType(const StructDecl& owner) {
	std::optional<Type> common;
	for (const HelperFunction* op: helpersNamed(owner.name + "::operator[]")) {
		if (op->definition->parameters.size() != 2) {
			continue;
		}
		const Type& returned = returnTypeOf(*op->definition);
		if (returned.isAuto || returnsVoid(*op->definition)) {
			return std::nullopt;
		}
		if (!common) {
			common = returned;
			continue;
		}
		if (!sameValueType(*common, returned) || common->isPointer != returned.isPointer
			|| common->arrayLength != returned.arrayLength
			|| common->innerArrayLengths != returned.innerArrayLengths) {
			return std::nullopt;
		}
	}
	return common;
}

bool Emitter::validMemberReceiver(const FunctionDecl& definition, const Expression& receiver) {
	if (!isComputedValue(receiver)) {
		const Expression& root = storeRoot(receiver);
		if (root.kind == ExpressionKind::Comma) return validMemberReceiver(definition, *root.right);
		if (root.kind == ExpressionKind::Conditional)
			return validMemberReceiver(definition, *root.arguments[0]) && validMemberReceiver(definition, *root.arguments[1]);
	}
	const AddressSpace space = definition.parameters[0].type.addressSpace;
	if (space == AddressSpace::Constant) return inConstantSpace(receiver);
	if (space != AddressSpace::Thread) return true;
	const OverloadArgument object = classifyArgument(receiver);
	return !(object.kind == OverloadArgument::Kind::Variable && !object.inThread);
}

static bool hasIndexStep(const Expression& expression) {
	for (const Expression* node = &expression; node; node = node->left.get()) {
		if (node->kind == ExpressionKind::Index) {
			return true;
		}
		if (node->kind != ExpressionKind::Member) {
			return false;
		}
	}
	return false;
}

void Emitter::prepareIndexReceiver(const Expression& receiver) {
	if (isComputedValue(receiver)) {
		_pendingObject = emitExpression(receiver);
		return;
	}
	const Expression* place = &receiver;
	while (place->kind == ExpressionKind::Comma) {
		emitExpression(*place->left);
		place = place->right.get();
	}
	if (isComputedValue(*place)) {
		_pendingObject = emitExpression(*place);
		return;
	}
	const Expression& root = storeRoot(*place);
	if (root.kind != ExpressionKind::Identifier) {
		if (pointerMemberType(root) || root.kind == ExpressionKind::Conditional) {
			_pendingObject = emitExpression(*place);
		}
		return;
	}
	if (!hasIndexStep(*place)) {
		if (place != &receiver) {
			_pendingObject = emitExpression(*place);
		}
		return;
	}
	const OverloadArgument info = classifyArgument(*place);
	if (!info.inThread) {
		_pendingObject = emitExpression(*place);
		return;
	}
	_pendingAddress = emitPlaceAddress(*place);
	const Id valueType = valueTypeAt(_pendingAddress);
	if (valueType != InvalidId) {
		_pendingObject = loadFrom(_pendingAddress, valueType);
	}
}

Emitter::HelperFunction* Emitter::resolveIndexOverload(const Expression& expression, const StructDecl& owner,
	std::vector<Id>& prepared, bool discard) {
	if (expression.arguments.size() != 1) {
		return nullptr;
	}
	const std::vector<HelperFunction*> set = helpersNamed(owner.name + "::operator[]");
	if (set.empty()) {
		return nullptr;
	}
	const Id savedObject = std::exchange(_pendingObject, InvalidId);
	const Id savedAddress = std::exchange(_pendingAddress, InvalidId);
	HelperFunction* op = nullptr;
	const auto run = [&] {
		prepareIndexReceiver(*expression.left);
		op = resolveOverload(expression, set, {}, {}, prepared, expression.left.get());
	};
	if (discard) {
		discardLifted(run);
		_pendingObject = savedObject;
		_pendingAddress = savedAddress;
	} else {
		run();
	}
	return op;
}

static ExpressionPtr cloneWithConditionalArm(const Expression& indexExpr, const Expression& receiver,
	size_t condDepth, const Expression& arm) {
	ExpressionPtr copy = std::make_unique<Expression>();
	copy->kind = indexExpr.kind;
	copy->isDereference = indexExpr.isDereference;
	copy->line = indexExpr.line;
	copy->height = indexExpr.height;
	copy->left = cloneExpression(receiver);
	ExpressionPtr* slot = &copy->left;
	for (size_t i = 0; i < condDepth; ++i) {
		slot = &(*slot)->left;
	}
	*slot = cloneExpression(arm);
	for (const ExpressionPtr& argument: indexExpr.arguments) {
		copy->arguments.push_back(cloneExpression(*argument));
	}
	return copy;
}

Id Emitter::emitConditionalIndex(const Expression& expression, bool allowVoid) {
	const Expression* target = expression.left.get();
	while (target->kind == ExpressionKind::Comma) {
		emitExpression(*target->left);
		target = target->right.get();
	}
	const Expression& cond = storeRoot(*target);
	size_t condDepth = 0;
	for (const Expression* node = target; node != &cond; node = node->left.get()) {
		++condDepth;
	}
	checkConditionalOperands(*cond.left, *cond.arguments[0], *cond.arguments[1]);
	const Id condition = emitCondition(*cond.left);
	const ExpressionPtr trueExpr = cloneWithConditionalArm(expression, *target, condDepth, *cond.arguments[0]);
	const ExpressionPtr falseExpr = cloneWithConditionalArm(expression, *target, condDepth, *cond.arguments[1]);

	const Id trueLabel = _builder.nextId();
	const Id falseLabel = _builder.nextId();
	const Id mergeLabel = _builder.nextId();
	_builder.emit(spirv::OpSelectionMerge, { mergeLabel, kSelectionControlNone });
	terminate(spirv::OpBranchConditional, { condition, trueLabel, falseLabel });

	const size_t mark = _builder.functionsMark();
	beginBlock(trueLabel);
	Id trueValue = emitIndex(*trueExpr, false, allowVoid);
	const Id trueEnd = _currentBlock;
	std::vector<spirv::Instruction> trueBody = _builder.takeFunctionsFrom(mark);

	beginBlock(falseLabel);
	Id falseValue = emitIndex(*falseExpr, false, allowVoid);
	const Id falseEnd = _currentBlock;
	const bool hasValue = trueValue != InvalidId && falseValue != InvalidId
		&& _builder.typeOf(trueValue) != _voidType && _builder.typeOf(falseValue) != _voidType;
	const Id type = hasValue ? conditionalType(_builder.typeOf(trueValue), _builder.typeOf(falseValue)) : InvalidId;
	if (hasValue) {
		falseValue = toConditionalType(falseValue, type);
	}
	terminate(spirv::OpBranch, { mergeLabel });
	std::vector<spirv::Instruction> falseBody = _builder.takeFunctionsFrom(mark);

	_builder.appendFunctions(std::move(trueBody));
	_currentBlock = trueEnd;
	_terminated = false;
	if (hasValue) {
		trueValue = toConditionalType(trueValue, type);
	}
	terminate(spirv::OpBranch, { mergeLabel });
	_builder.appendFunctions(std::move(falseBody));

	beginBlock(mergeLabel);
	return hasValue
		? _builder.emitTyped(spirv::OpPhi, type, { trueValue, trueEnd, falseValue, falseEnd })
		: InvalidId;
}

// Whether a place chain goes through an overloaded operator[] call: what that returns decides whether the
// chain is a place, whatever the call's own receiver is.
bool Emitter::throughIndexOperator(const Expression& place) {
	for (const Expression* node = &place; node->kind == ExpressionKind::Member || node->kind == ExpressionKind::Index;
		node = node->left.get()) {
		if (indexOperatorOwner(*node)) {
			return true;
		}
	}
	return false;
}

static bool containsReturn(const Statement& s) {
	const auto any = [](const std::vector<StatementPtr>& list) {
		return std::any_of(list.begin(), list.end(), [](const StatementPtr& c) { return containsReturn(*c); });
	};
	const auto sub = [](const StatementPtr& c) { return c && containsReturn(*c); };
	return s.kind == StatementKind::Return || any(s.children) || sub(s.thenBranch) || sub(s.elseBranch)
		|| sub(s.forBody) || sub(s.whileBody) || any(s.switchPreamble)
		|| std::any_of(s.switchCases.begin(), s.switchCases.end(), [&](const SwitchCase& c) { return any(c.body); });
}

// Why a reference-returning operator[] cannot be inlined as a place; empty when it can.
static std::string indexOperatorUnlowered(const FunctionDecl& definition) {
	const Statement* body = definition.body.get();
	if (definition.parameters.size() != 2 || definition.parameters[1].isReference
		|| definition.parameters[1].type.isPointer || definition.parameters[1].type.resource != ResourceKind::None) {
		return "this index parameter is a reference, a pointer or a resource";
	}
	if (!body || body->kind != StatementKind::Compound || body->children.empty()
		|| body->children.back()->kind != StatementKind::Return || !body->children.back()->expression) {
		return "this body does not end in a return";
	}
	for (size_t i = 0; i + 1 < body->children.size(); ++i) {
		if (containsReturn(*body->children[i])) {
			return "this body returns before its last statement";
		}
	}
	const ExpressionKind returned = body->children.back()->expression->kind;
	if (returned != ExpressionKind::Identifier && returned != ExpressionKind::Member
		&& returned != ExpressionKind::Index) {
		return "this return is not a plain place (a conditional or a call)";
	}
	return {};
}

// The operator[] an index expression calls, when that returns a reference a store can go through.
const FunctionDecl* Emitter::indexOperatorPlace(const Expression& index) {
	const StructDecl* owner = indexOperatorOwner(index);
	std::vector<Id> prepared;
	const HelperFunction* op = owner ? resolveIndexOverload(index, *owner, prepared, true) : nullptr;
	return op && op->definition->returnsReference && !op->definition->returnType.isConst ? op->definition : nullptr;
}

// The place a chain names once the operator[] call nearest its head is inlined: the address that call
// returns is bound to a hidden reference and the chain is rewritten to start at it (o[1].val becomes ref.val).
// Null when the chain has no such call, or has one that "which" leaves as a call. The rewritten chain lives as
// long as the emitter, like a pointer temporary: expressions are remembered by address.
const Expression* Emitter::bindIndexOperatorPlace(const Expression& place, IndexPlace which) {
	const Expression* call = &place;
	size_t depth = 0;
	while ((call->kind == ExpressionKind::Member || call->kind == ExpressionKind::Index) && !indexOperatorOwner(*call)) {
		call = call->left.get();
		++depth;
	}
	if (call->kind != ExpressionKind::Index || !indexOperatorOwner(*call)) {
		return nullptr;
	}
	if (which != IndexPlace::Required) {
		const FunctionDecl* op = indexOperatorPlace(*call);
		if (!op || (which == IndexPlace::Lowerable && !indexOperatorUnlowered(*op).empty())) {
			return nullptr;
		}
	}
	Type referenced;
	const Id address = emitIndexOperatorAddress(*call, *indexOperatorOwner(*call), referenced);
	auto name = std::make_unique<Expression>();
	name->kind = ExpressionKind::Identifier;
	name->name = "%operator_index_result" + std::to_string(address);
	name->line = place.line;
	Binding binding;
	binding.id = address;
	binding.isPointer = true;
	binding.pointeeType = valueTypeAt(address);
	binding.pointeeMsl = referenced;
	binding.structType = referenced.namedType.empty() ? nullptr : _unit.findStruct(referenced.namedType);
	binding.isAddress = true;
	_bindings[name->name] = binding;
	if (depth == 0) {
		_pointerTemps.push_back(std::move(*name));
		return &_pointerTemps.back();
	}
	_pointerTemps.push_back(std::move(*cloneExpression(place)));
	Expression* parent = &_pointerTemps.back();
	for (size_t i = 1; i < depth; ++i) {
		parent = parent->left.get();
	}
	parent->left = std::move(name);
	return &_pointerTemps.back();
}

// A copy of an index, member or step expression with another expression as its object, kept like the above.
const Expression& Emitter::withObject(const Expression& expression, const Expression& object) {
	_pointerTemps.emplace_back();
	Expression& copy = _pointerTemps.back();
	copy.kind = expression.kind;
	copy.unaryOperator = expression.unaryOperator;
	copy.line = expression.line;
	copy.left = cloneExpression(object);
	for (const ExpressionPtr& argument: expression.arguments) {
		copy.arguments.push_back(cloneExpression(*argument));
	}
	return copy;
}

// A write through a non-const "thread T& operator[](I) thread" (cristim/mslc#470). A Function pointer cannot be
// returned from an OpFunction or merged by OpPhi, so the callee is inlined: "this" is bound to the caller's own
// object (no copy), the statements before its one terminal "return <place>;" are emitted here, and the address
// of that place is the result, which the caller then stores through. A receiver that is itself such a call is
// bound first; one that is a value (S{...}[1] = x) is a temporary the write lands in, as on Apple.
Id Emitter::emitIndexOperatorAddress(const Expression& expression, const StructDecl& owner, Type& referenced) {
	if (const Expression* object = bindIndexOperatorPlace(*expression.left, IndexPlace::Lowerable)) {
		return emitIndexOperatorAddress(withObject(expression, *object), owner, referenced);
	}
	const Id savedObject = std::exchange(_pendingObject, InvalidId);
	const Id savedAddress = std::exchange(_pendingAddress, InvalidId);
	std::vector<Id> prepared;
	HelperFunction* op = resolveIndexOverload(expression, owner, prepared, false);
	const FunctionDecl& definition = *op->definition;
	if (!definition.returnsReference || definition.returnType.isConst
		|| !definition.parameters[0].isMutableReference()) {
		throw CompileError("expression is not assignable");
	}
	const std::string quoted = "\"" + owner.name + "::operator[]\"";
	const auto unsupported = [&](const std::string& why) {
		return CompileError("writing through " + quoted + " is lowered only when its body is statements then one "
			"final \"return <place>;\" and its index is taken by value; " + why + " (cristim/mslc#470)");
	};
	if (const std::string why = indexOperatorUnlowered(definition); !why.empty()) {
		throw unsupported(why);
	}
	const Parameter& index = definition.parameters[1];
	const Statement* body = definition.body.get();
	const Expression& returned = *body->children.back()->expression;
	referenced = returnTypeOf(definition);
	if (std::find(_inlining.begin(), _inlining.end(), &definition) != _inlining.end()) {
		throw CompileError("recursive call: " + quoted + " calls itself; SPIR-V for Vulkan forbids recursion");
	}
	const Expression& receiver = *expression.left;
	// With one candidate nothing ranked "this", so a const object is refused here, as Apple refuses it.
	std::optional<bool> constValue;
	const OverloadArgument called = classifyReceiver(receiver, constValue, false);
	if (called.kind == OverloadArgument::Kind::Variable ? called.inThread && !called.changeable
		: constValue.value_or(false)) {
		throw CompileError("no viable overloaded operator[]: " + quoted + " is not const, and the object it is "
			"called on is const");
	}
	if (!validMemberReceiver(definition, receiver)) {
		throw CompileError("the member function \"operator[]\" is called on an object in device, constant or "
			"threadgroup memory, which Apple rejects");
	}
	const Id indexValue = convertImplicit(prepared.empty() ? emitExpression(*expression.arguments[0]) : prepared[0],
		declaredTypeOf(index.type));
	Id thisAddress = std::exchange(_pendingAddress, InvalidId);
	const Id object = std::exchange(_pendingObject, InvalidId);
	if (thisAddress == InvalidId && isComputedValue(receiver) && object != InvalidId) {
		const Expression* tail = &receiver;
		while (tail->kind == ExpressionKind::Comma) {
			tail = tail->right.get();
		}
		if (_referenceCalls.count(operatorCall(*tail) ? operatorCall(*tail) : tail)) {
			throw unsupported("the object is what a call returns by reference, which mslc reads as a copy");
		}
		thisAddress = _builder.emitDeclTyped(spirv::OpVariable,
			_types.pointer(spirv::StorageClass::Function, _builder.typeOf(object)),
			{ static_cast<uint32_t>(spirv::StorageClass::Function) });
		_builder.emit(spirv::OpStore, { thisAddress, object });
	} else if (thisAddress == InvalidId) {
		thisAddress = emitPlaceAddress(receiver);
	}
	noteCall(definition);

	struct Frame {
		Emitter& e;
		std::map<std::string, Binding> bindings, fileScope;
		FileScopeView::Stack views;
		std::vector<JumpTarget> jumps;
		const FunctionDecl* helper;
		explicit Frame(Emitter& emitter) : e(emitter), bindings(std::move(emitter._bindings)),
			fileScope(std::move(emitter._fileScopeBound)), views(std::move(emitter._fileScopeViews)),
			jumps(std::move(emitter._jumpTargets)), helper(emitter._helper) {
			e._bindings.clear();
			e._fileScopeBound.clear();
			e._fileScopeViews.clear();
			e._jumpTargets.clear();
		}
		~Frame() {
			e._bindings = std::move(bindings);
			e._fileScopeBound = std::move(fileScope);
			e._fileScopeViews = std::move(views);
			e._jumpTargets = std::move(jumps);
			e._helper = helper;
			e._inlining.pop_back();
		}
	};
	_inlining.push_back(&definition);
	const Frame frame(*this);
	_helper = &definition;
	bindFileScopeArrays(definition.globalsBefore);
	bindLocal(definition.parameters[0].name, thisAddress, declaredTypeOf(definition.parameters[0].type),
		definition.parameters[0].type);
	if (!index.name.empty()) {
		const Id type = declaredTypeOf(index.type);
		const Id variable = _builder.emitDeclTyped(spirv::OpVariable,
			_types.pointer(spirv::StorageClass::Function, type), { static_cast<uint32_t>(spirv::StorageClass::Function) });
		_builder.emit(spirv::OpStore, { variable, indexValue });
		bindLocal(index.name, variable, type, index.type);
	}
	for (size_t i = 0; i + 1 < body->children.size(); ++i) {
		emitStatement(*body->children[i]);
	}
	std::vector<const Expression*> calls;
	checkReferenceReturned(returned, calls);
	const Id address = emitPlaceAddress(returned);
	if (_types.storageClassOf(_builder.typeOf(address)) != spirv::StorageClass::Function) {
		throw unsupported("this returns a place outside the object's own storage");
	}
	_pendingObject = savedObject;
	_pendingAddress = savedAddress;
	return address;
}

Id Emitter::emitIndex(const Expression& expression, bool asAddress, bool allowVoid) {
	if (!asAddress) {
		rejectAtomicMemberUse(expression);
	}
	if (const StructDecl* owner = indexOperatorOwner(expression)) {
		if (expression.arguments.size() != 1)
			throw CompileError("expected exactly one index, found " + std::to_string(expression.arguments.size()));
		const std::vector<HelperFunction*> set = helpersNamed(owner->name + "::operator[]");
		if (set.empty()) throw CompileError("struct \"" + owner->name + "\" has no operator[]");
		if (asAddress) return emitPlaceAddress(expression);
		// m[1][0]: the receiver is the object the first call refers to, not a copy of it.
		if (const Expression* object = bindIndexOperatorPlace(*expression.left, IndexPlace::Lowerable)) {
			const Expression& call = withObject(expression, *object);
			const Id value = emitIndex(call, false, allowVoid);
			if (_referenceCalls.count(&call)) {
				_referenceCalls.insert(&expression);
			}
			return value;
		}
		const Expression* target = expression.left.get();
		while (target->kind == ExpressionKind::Comma) {
			target = target->right.get();
		}
		if (!isComputedValue(*target) && storeRoot(*target).kind == ExpressionKind::Conditional
			&& std::any_of(set.begin(), set.end(), [](const HelperFunction* op) {
				return op->definition->parameters.size() == 2 && op->definition->parameters[0].isMutableReference();
			})) {
			std::vector<Id> probePrepared;
			HelperFunction* chosen = resolveIndexOverload(expression, *owner, probePrepared, true);
			if (chosen && chosen->definition->parameters[0].isMutableReference()) {
				return emitConditionalIndex(expression, allowVoid);
			}
		}
		const Id savedObject = std::exchange(_pendingObject, InvalidId);
		const Id savedAddress = std::exchange(_pendingAddress, InvalidId);
		std::vector<Id> prepared;
		HelperFunction* op = resolveIndexOverload(expression, *owner, prepared, false);
		if (op->definition == _helper)
			throw CompileError("recursive call: \"" + op->definition->name
				+ "\" calls itself; SPIR-V for Vulkan forbids recursion (Apple's compiler accepts it)");
		if (!allowVoid && returnsVoid(*op->definition))
			throw CompileError("a call to \"" + op->definition->name + "\" returns void and has no value");
		const Id result = emitHelperCall(expression, *op, expression.left.get(), prepared);
		_pendingObject = savedObject;
		_pendingAddress = savedAddress;
		return result;
	}

	// A helper's device or constant pointer parameter points at one element of
	// its buffer: an index steps it by the element's Metal size, in bytes.
	{
		const Binding* pointed = nullptr;
		if (expression.left->kind == ExpressionKind::Identifier) {
			pointed = findBinding(*expression.left);
		} else if (const Expression* tail = pointerTailRoot(*expression.left)) {
			// (p - 1)[i], *(p + n) and *p++: the pointer is a value, bound for this access.
			pointed = findBinding(*tail);
		}
		if (pointed && pointed->elementPointer) {
			if (expression.arguments.size() != 1) {
				throw CompileError("expected exactly one index, found "
					+ std::to_string(expression.arguments.size()));
			}
			const bool packed = pointed->pointeeMsl.isPacked;
			const bool bytes = _types.isBool(pointed->pointeeType);
			const Id stepped = elementStep(pointerValueOf(*pointed), *expression.arguments[0],
				packed ? _types.packedStorage(pointed->pointeeMsl.scalar, pointed->pointeeMsl.vectorWidth)
					: bytes ? _types.boolStorage(pointed->pointeeType)
					: pointed->pointeeType,
				_types.blockStride(pointed->pointeeType, packed));
			const Id address = packed ? packedVectorAddress(stepped, pointed->pointeeType)
				: bytes ? boolAddress(stepped, pointed->pointeeType) : stepped;
			return asAddress ? address : loadFromBuffer(address, pointed->pointeeType);
		}
	}

	size_t depth = 0;
	if (arrayRootBinding(expression, depth)) {
		return emitLocalArrayIndex(expression, asAddress);
	}

	if (const auto element = emitArrayMemberElement(expression, asAddress)) {
		return *element;
	}

	const std::optional<Binding> member = pointerMemberBinding(*expression.left);
	if (!member && isElementAccess(expression)) {
		return emitElementAccess(expression, asAddress);
	}

	if (!member && expression.left->kind != ExpressionKind::Identifier) {
		throw CompileError(expression.isDereference ? kDereferenceOperand
			: "indexing an expression is not supported yet; index a parameter or local directly");
	}

	const std::string& name = member ? expression.left->memberName : expression.left->name;
	const Binding* found = member ? &*member : findBinding(*expression.left);
	if (!found || !found->isPointer) {
		throw CompileError("\"" + name + "\" is not a pointer, so it cannot "
			"be indexed");
	}

	const Binding& binding = *found;

	if (expression.isDereference && !binding.isBuffer && !binding.pointeeMsl.arrayLength) {
		throw CompileError(notAPointer(name));
	}
	if (binding.pointeeMsl.isAtomic) {
		throw CompileError("\"" + name + "\" points at atomics, which are read and written "
			"only by the atomic_*_explicit functions");
	}

	if (expression.arguments.size() != 1) {
		throw CompileError("expected exactly one index, found " +
			std::to_string(expression.arguments.size()));
	}

	const Id index = stepIndex(*expression.arguments[0],
		binding.bufferPointeeType != InvalidId ? "buffer element" : "matrix column");

	// A buffer is reached through its address rather than a descriptor, so
	// the access chain starts from the loaded pointer. The result is a
	// pointer in the buffer's own storage class, because the result class of
	// an access chain has to match its base.
	if (binding.bufferPointeeType != InvalidId) {
		const Id base = bufferBase(binding);

		// A matrix reference holds the address of the matrix itself, so an index
		// names one of its columns.
		if (!binding.isBuffer) {
			if (const auto* matrix = _types.matrixInfo(binding.pointeeType)) {
				const Id column = _builder.emitTyped(spirv::OpAccessChain,
					_types.pointer(spirv::StorageClass::PhysicalStorageBuffer, matrix->column),
					{ base, index });
				return asAddress ? column : loadFromBuffer(column, matrix->column);
			}
		}

		const bool packed = binding.pointeeMsl.isPacked;
		const bool bytes = _types.isBool(binding.pointeeType);
		const Id resultType = _types.pointer(spirv::StorageClass::PhysicalStorageBuffer,
			packed ? _types.packedStorage(binding.pointeeMsl.scalar, binding.pointeeMsl.vectorWidth)
				: bytes ? _types.boolStorage(binding.pointeeType)
				: binding.pointeeType);

		// A buffer's pointee is { T runtime_array[] }, so an element is member
		// 0 and then the index. A struct pointee is indexed directly.
		Id address = binding.isBuffer
			? _builder.emitTyped(spirv::OpAccessChain, resultType,
				{ base, constantU32(0), index })
			: _builder.emitTyped(spirv::OpAccessChain, resultType, { base, index });

		if (packed) {
			address = packedVectorAddress(address, binding.pointeeType);
		} else if (bytes) {
			address = boolAddress(address, binding.pointeeType);
		}

		return asAddress ? address : loadFromBuffer(address, binding.pointeeType);
	}

	// Indexing a matrix names one of its columns, not another matrix, and an array
	// names one of its elements.
	const auto* matrix = _types.matrixInfo(binding.pointeeType);
	const Id arrayElement = _types.arrayElement(binding.pointeeType);
	if (arrayElement != InvalidId) {
		const Expression& at = *expression.arguments[0];
		if (const auto literal = literalIndex(at); literal && *literal >= *binding.pointeeMsl.arrayLength) {
			throw CompileError("the index " + std::to_string(*literal) + " is outside the array \""
				+ expression.left->name + "\" of " + std::to_string(*binding.pointeeMsl.arrayLength));
		}
	}
	const Id elementType = arrayElement != InvalidId ? arrayElement : matrix ? matrix->column : binding.pointeeType;
	const Id address = _builder.emitTyped(spirv::OpAccessChain,
		_types.pointer(binding.storageClass, elementType),
		{ binding.id, index });

	// A reference local bound to a place in a buffer holds that place's address,
	// so a load through it carries the buffer's Aligned operand.
	if (binding.storageClass == spirv::StorageClass::PhysicalStorageBuffer) {
		return asAddress ? address : loadFromBuffer(address, elementType);
	}

	return asAddress ? address : loadFrom(address, elementType);
}

// An index whose left side is a vector, as opposed to a buffer or a matrix. A
// buffer pointer and a matrix are the names whose index is one access
// chain step; anything else that is indexed is a value, and the element access
// finds out whether it is a vector.
bool Emitter::isElementAccess(const Expression& expression) const {
	if (expression.isDereference) {
		return false;
	}

	if (expression.left->kind != ExpressionKind::Identifier) {
		return true;
	}

	const Binding* found = findBinding(*expression.left);
	if (!found) {
		return _constants.count(expression.left->name) > 0;
	}
	return !found->isBuffer && !_types.matrixInfo(found->pointeeType)
		&& _types.arrayElement(found->pointeeType) == InvalidId;
}

// The index of a literal, with a sign. Anything else is not known here and is
// emitted and indexed at run time.
std::optional<int64_t> literalIndex(const Expression& expression) {
	constexpr uint64_t kBeyondAnyWidth = uint64_t(1) << 40;
	switch (expression.kind) {
		case ExpressionKind::BoolLiteral: return expression.boolValue ? 1 : 0;
		case ExpressionKind::IntLiteral:
			if (expression.enumName == "metal::component") {
				return std::nullopt;
			}
			return static_cast<int64_t>(std::min(expression.intValue, kBeyondAnyWidth));
		case ExpressionKind::Unary: {
			const auto operand = literalIndex(*expression.left);
			if (!operand) {
				return std::nullopt;
			}
			if (expression.unaryOperator == UnaryOperator::Plus) {
				return operand;
			}
			return expression.unaryOperator == UnaryOperator::Negate
				? std::optional<int64_t>(-*operand) : std::nullopt;
		}
		default: return std::nullopt;
	}
}

// Apple takes any integer, or a bool, as the index of a vector and leaves an
// out-of-range one undefined. A literal that is out of range cannot be
// lowered to a valid module, so it is rejected; a run-time one is not checked,
// which is the same undefined behaviour. The index is made 32 bits wide here
// and its own type is checked here, so the lowering does not depend on what
// the generic index path relabels it as.
Emitter::ElementIndex Emitter::elementIndex(const Expression& expression, uint32_t width) {
	requireEnumValue("", expression, "a vector index");
	if (const auto literal = literalIndex(expression)) {
		if (*literal < 0 || *literal >= static_cast<int64_t>(width)) {
			throw CompileError("the index " + std::to_string(*literal) + " is outside a vector of "
				+ std::to_string(width) + " components");
		}
		return { static_cast<uint32_t>(*literal), InvalidId };
	}

	return { std::nullopt, wordIndex(emitExpression(expression), "vector") };
}

// An index operand as a 32-bit integer id. Apple takes any integer, or a bool,
// and nothing else: a float, a vector, a struct or a pointer is not an index.
Id Emitter::wordIndex(Id index, const char* what) {
	const Id type = _builder.typeOf(index);
	if (type == _boolType) {
		return convert(index, type, _uintType);
	}

	if (_types.vectorWidth(type) != 1 || _types.bitWidth(type) == 0 || _types.isFloat(type)) {
		throw CompileError(std::string("the index of a ") + what + " has to be an integer or a bool");
	}

	return _types.bitWidth(type) == 32 ? index : convert(index, type, _uintType);
}

Id Emitter::stepIndex(const Expression& expression, const char* what) {
	const Id index = wordIndex(emitNonComponent(expression, std::string("the ") + what + " index"), what);
	_builder.setType(index, _uintType);
	return index;
}

// v[i] where v is a vector: one component of it. As a value it is taken out of
// the loaded vector. As a place it is an access chain into the vector's own
// storage, so a store changes that lane and no other.
// m[i] where m is a matrix value, such as a constant: column i. A composite has no
// run-time extract, so a variable index goes through a copy in a Function variable.
Id Emitter::emitMatrixValueColumn(Id matrixValue, const TypeTable::MatrixInfo& matrix, const Expression& index) {
	if (const auto literal = literalIndex(index)) {
		if (*literal < 0 || *literal >= static_cast<int64_t>(matrix.columns)) {
			throw CompileError("the index " + std::to_string(*literal) + " is outside a matrix of "
				+ std::to_string(matrix.columns) + " columns");
		}
		return _builder.emitTyped(spirv::OpCompositeExtract, matrix.column,
			{ matrixValue, static_cast<uint32_t>(*literal) });
	}

	const Id at = stepIndex(index, "matrix column");
	const Id matrixType = _builder.typeOf(matrixValue);
	const Id copy = _builder.emitDeclTyped(spirv::OpVariable,
		_types.pointer(spirv::StorageClass::Function, matrixType),
		{ static_cast<uint32_t>(spirv::StorageClass::Function) });
	_builder.emit(spirv::OpStore, { copy, matrixValue });
	const Id address = _builder.emitTyped(spirv::OpAccessChain,
		_types.pointer(spirv::StorageClass::Function, matrix.column), { copy, at });
	return loadFrom(address, matrix.column);
}

Id Emitter::emitElementAccess(const Expression& expression, bool asAddress) {
	const Expression& base = *expression.left;
	const std::string notAVector = "only an element of a vector is lowered here; a matrix element "
		"of a buffer or a struct member is not lowered yet";

	if (!asAddress) {
		const Id vector = emitExpression(base);
		const Id type = _builder.typeOf(vector);
		if (const Id element = _types.arrayElement(type); element != InvalidId) {
			// An element of an array value (a call's result): a constant index is read out of the
			// value, any other one through a temporary the value is stored in.
			const Expression& at = *expression.arguments[0];
			if (const auto literal = literalIndex(at); literal && (*literal < 0 || *literal >= _types.arrayLength(type))) {
				throw CompileError("the index " + std::to_string(*literal) + " is outside an array of "
					+ std::to_string(_types.arrayLength(type)));
			} else if (literal) {
				return _builder.emitTyped(spirv::OpCompositeExtract, element, { vector, static_cast<uint32_t>(*literal) });
			}
			const Id variable = _builder.emitDeclTyped(spirv::OpVariable,
				_types.pointer(spirv::StorageClass::Function, type),
				{ static_cast<uint32_t>(spirv::StorageClass::Function) });
			_builder.emit(spirv::OpStore, { variable, vector });
			const Id address = _builder.emitTyped(spirv::OpAccessChain,
				_types.pointer(spirv::StorageClass::Function, element), { variable, stepIndex(at, "array element") });
			return loadFrom(address, element);
		}
		if (const auto* matrix = _types.matrixInfo(type)) {
			return emitMatrixValueColumn(vector, *matrix, *expression.arguments[0]);
		}
		const Id component = _types.componentOf(type);
		if (component == InvalidId) {
			throw CompileError(notAVector);
		}

		const ElementIndex index = elementIndex(*expression.arguments[0], _types.vectorWidth(type));
		return index.constant
			? _builder.emitTyped(spirv::OpCompositeExtract, component, { vector, *index.constant })
			: _builder.emitTyped(spirv::OpVectorExtractDynamic, component, { vector, index.id });
	}

	if (base.kind == ExpressionKind::Member && !structOf(*base.left)) {
		throw CompileError("assigning to an element of a swizzle is not lowered yet");
	}

	const Id address = emitPlaceAddress(base);
	const Id vectorType = valueTypeAt(address);
	const auto storageClass = _types.storageClassOf(_builder.typeOf(address));
	if (vectorType == InvalidId || !storageClass) {
		throw CompileError("assigning to an element of a value that is not a local, a struct "
			"member or a buffer element");
	}

	// m[c] as a place, where m is a matrix in a buffer, a struct member or threadgroup memory:
	// the column's own address, which a store, a swizzle store or a further [r] then uses.
	if (const auto* matrix = _types.matrixInfo(vectorType)) {
		Id column = InvalidId;
		if (const auto literal = literalIndex(*expression.arguments[0])) {
			if (*literal < 0 || *literal >= static_cast<int64_t>(matrix->columns)) {
				throw CompileError("the index " + std::to_string(*literal) + " is outside a matrix of "
					+ std::to_string(matrix->columns) + " columns");
			}
			column = constantU32(static_cast<uint32_t>(*literal));
		} else {
			column = stepIndex(*expression.arguments[0], "matrix column");
		}
		return _builder.emitTyped(spirv::OpAccessChain, _types.pointer(*storageClass, matrix->column),
			{ address, column });
	}

	const Id component = _types.componentOf(vectorType);
	if (component == InvalidId) {
		throw CompileError(notAVector);
	}

	const ElementIndex index = elementIndex(*expression.arguments[0], _types.vectorWidth(vectorType));

	// The lanes of a bool vector in a buffer are bytes of an array, so the lane is
	// the byte's address, and a store through it still converts to a bool first.
	if (_byteAddresses.count(address) > 0) {
		// An unaligned vector is an array of the bytes of each component.
		const Id slot = _types.arrayElement(_types.pointeeOf(_builder.typeOf(address)));
		return boolAddress(_builder.emitTyped(spirv::OpAccessChain,
			_types.pointer(*storageClass, slot != InvalidId ? slot : _types.scalar(ScalarKind::UChar)),
			{ address, index.constant ? constantU32(*index.constant) : index.id }), component);
	}

	return _builder.emitTyped(spirv::OpAccessChain, _types.pointer(*storageClass, component),
		{ address, index.constant ? constantU32(*index.constant) : index.id });
}

} // namespace mslc
