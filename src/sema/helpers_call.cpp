#include "sema/emitter.h"

namespace mslc {

// A name, or an element of a local array of scalars: what a reference binds without question.
bool Emitter::isWholeVariable(const Expression& expression) const {
	const Expression* root = &expression;
	while (root->kind == ExpressionKind::Index) {
		root = root->left.get();
	}
	if (root->kind != ExpressionKind::Identifier) {
		return false;
	}
	if (root == &expression) {
		return true;
	}
	const Binding* binding = findBinding(*root);
	return binding && binding->pointeeMsl.arrayLength
		&& binding->pointeeMsl.vectorWidth <= 1 && binding->pointeeMsl.matrixColumns == 0
		&& binding->pointeeMsl.namedType.empty();
}

// A name, an element or a member of one, with nothing in it that evaluating twice would repeat.
bool Emitter::isPlainVariable(const Expression& expression) const {
	switch (expression.kind) {
		case ExpressionKind::Identifier: return true;
		case ExpressionKind::Member: return isPlainVariable(*expression.left);
		case ExpressionKind::Index:
			return isPlainVariable(*expression.left) && expression.arguments.size() == 1
				&& (expression.arguments[0]->kind == ExpressionKind::IntLiteral
					|| expression.arguments[0]->kind == ExpressionKind::Identifier);
		default: return false;
	}
}

Emitter::OverloadArgument Emitter::classifyArgument(const Expression& expression) {
	OverloadArgument argument;
	argument.expression = &expression;
	const bool place = (expression.kind == ExpressionKind::Identifier
		|| expression.kind == ExpressionKind::Index || expression.kind == ExpressionKind::Member)
		&& !isComputedValue(expression);
	argument.kind = place ? OverloadArgument::Kind::Variable : OverloadArgument::Kind::Value;
	if (expression.kind == ExpressionKind::Identifier) {
		if (const Binding* binding = findResourceBinding(expression.name, expression.fileScope)) {
			const bool array = binding->isPointer && binding->pointeeMsl.arrayLength
				&& (binding->storageClass == spirv::StorageClass::Function
					|| binding->storageClass == spirv::StorageClass::Workgroup)
				&& !binding->isAddress;
			if (binding->pointeeMsl.resource != ResourceKind::None) {
				argument.kind = OverloadArgument::Kind::Resource;
			} else if (array) {
				argument.kind = OverloadArgument::Kind::Array;
			}
			argument.binding = binding;
			argument.pointerLike = argument.kind == OverloadArgument::Kind::Variable
				&& (binding->pointeeMsl.isPointer || binding->pointeeMsl.arrayLength || binding->isBuffer
					|| binding->elementPointer);
		}
	} else if (expression.kind == ExpressionKind::Unary && expression.unaryOperator == UnaryOperator::AddressOf) {
		argument.pointerLike = true;
	}
	if (const Binding* aggregate = resourceAggregate(expression)) {
		argument.resourceStruct = aggregate->resourceStruct;
		return argument;
	}
	if (argument.kind == OverloadArgument::Kind::Variable) {
		const Expression& root = storeRoot(expression);
		const Binding* local = root.kind == ExpressionKind::Identifier && !root.fileScope
			? findResourceBinding(root.name) : nullptr;
		argument.inConstant = inConstantSpace(expression);
		argument.inThread = local && !local->isBuffer && local->bufferPointeeType == InvalidId
			&& local->storageClass == spirv::StorageClass::Function && !argument.inConstant;
		argument.changeable = argument.inThread && !local->readOnly && !hasConstMember(expression);
	}
	return argument;
}

bool Emitter::hasConstMember(const Expression& expression) {
	for (const Expression* node = &expression; node; node = node->left.get()) {
		if (node->kind == ExpressionKind::Member) {
			if (const StructDecl* parent = structOf(*node->left)) {
				std::string name;
				const size_t field = fieldIndexOf(*parent, node->memberName, name);
				if (field < parent->fields.size() && parent->fields[field].type.isConst) {
					return true;
				}
			}
			continue;
		}
		if (node->kind == ExpressionKind::Index && !indexOperatorOwner(*node)) {
			continue;
		}
		break;
	}
	return false;
}

std::optional<bool> Emitter::prvalueConstness(const Expression& expression, bool allowEmit) {
	switch (expression.kind) {
		case ExpressionKind::Comma: return prvalueConstness(*expression.right, allowEmit);
		case ExpressionKind::Conditional: {
			const std::optional<bool> a = prvalueConstness(*expression.arguments[0], allowEmit);
			const std::optional<bool> b = prvalueConstness(*expression.arguments[1], allowEmit);
			return !a || !b ? std::nullopt : std::optional<bool>(*a || *b);
		}
		case ExpressionKind::Binary:
		case ExpressionKind::Unary:
		case ExpressionKind::Assign:
			if (const Expression* op = operatorCall(expression)) {
				return prvalueConstness(*op, allowEmit);
			}
			return false;
		case ExpressionKind::Call: {
			if (const Expression* op = operatorCall(expression)) {
				return prvalueConstness(*op, allowEmit);
			}
			std::optional<bool> agreed;
			bool exact = false;
			if (!expression.left->hasTemplateArguments && expression.left->kind == ExpressionKind::Identifier) {
				std::set<std::string> adl;
				const std::vector<std::string> names = namesOfCall(expression, &adl);
				if (visibleTemplates(names, adl).empty()) {
					exact = true;
					for (const std::string& name: names) {
						for (const HelperFunction* entry: helpersNamed(name)) {
							if (entry->firstOrder > callerOrder()
								|| !acceptsArgumentCount(entry->definition->parameters, expression.arguments.size())) {
								continue;
							}
							const Type& ret = returnTypeOf(*entry->definition);
							if (ret.isAuto || (agreed && *agreed != ret.isConst)) {
								exact = false;
								break;
							}
							agreed = ret.isConst;
						}
						if (!exact) break;
					}
				}
			} else if (!expression.left->hasTemplateArguments && expression.left->kind == ExpressionKind::Member) {
				if (const StructDecl* owner = structOf(*expression.left->left);
					owner && memberTemplatesOf(owner->name, expression.left->memberName).empty()) {
					std::optional<bool> baseConst;
					const OverloadArgument base = classifyReceiver(*expression.left->left, baseConst, allowEmit);
					if (baseConst) {
						exact = true;
						for (const HelperFunction* entry: helpersNamed(owner->name + "::" + expression.left->memberName)) {
							if (entry->firstOrder > callerOrder()
								|| !acceptsArgumentCount(entry->definition->parameters, expression.arguments.size() + 1)
								|| receiverCost(base, *baseConst, entry->definition->parameters[0]).rank == kNoConversion) {
								continue;
							}
							const Type& ret = returnTypeOf(*entry->definition);
							if (ret.isAuto || (agreed && *agreed != ret.isConst)) {
								exact = false;
								break;
							}
							agreed = ret.isConst;
						}
					}
				}
			}
			if (exact && agreed) {
				return *agreed;
			}
			if (!allowEmit) {
				return std::nullopt;
			}
			const Id savedPending = std::exchange(_pendingObject, InvalidId);
			const Id savedAddress = std::exchange(_pendingAddress, InvalidId);
			const HelperFunction* chosen = nullptr;
			discardLifted([&] {
				const Expression* recv = nullptr;
				std::vector<Id> prep;
				chosen = findHelper(expression, recv, prep);
			});
			_pendingObject = savedPending;
			_pendingAddress = savedAddress;
			if (!chosen) {
				return false;
			}
			const Type& ret = returnTypeOf(*chosen->definition);
			return !ret.isAuto && ret.isConst;
		}
		case ExpressionKind::Index:
			if (const StructDecl* owner = indexOperatorOwner(expression)) {
				std::optional<bool> baseConst;
				const OverloadArgument base = classifyReceiver(*expression.left, baseConst, allowEmit);
				if (!baseConst) {
					return std::nullopt;
				}
				std::optional<bool> agreed;
				bool exact = true;
				for (const HelperFunction* entry: helpersNamed(owner->name + "::operator[]")) {
					if (entry->definition->parameters.size() != 2
						|| receiverCost(base, *baseConst, entry->definition->parameters[0]).rank == kNoConversion) {
						continue;
					}
					const Type& ret = returnTypeOf(*entry->definition);
					if (ret.isAuto || (agreed && *agreed != ret.isConst)) {
						exact = false;
						break;
					}
					agreed = ret.isConst;
				}
				if (exact && agreed) {
					return *agreed;
				}
				if (!allowEmit) {
					return std::nullopt;
				}
				std::vector<Id> prep;
				const HelperFunction* chosen = resolveIndexOverload(expression, *owner, prep, true);
				if (!chosen) {
					return false;
				}
				const Type& ret = returnTypeOf(*chosen->definition);
				return !ret.isAuto && ret.isConst;
			}
			return isComputedValue(expression) ? prvalueConstness(*expression.left, allowEmit) : std::optional<bool>(false);
		case ExpressionKind::Member:
			if (!isComputedValue(expression)) {
				return false;
			}
			return hasConstMember(expression) ? std::optional<bool>(true) : prvalueConstness(*expression.left, allowEmit);
		default: return false;
	}
}

Emitter::OverloadArgument Emitter::classifyReceiver(const Expression& receiver, std::optional<bool>& constValue,
	bool allowEmit) {
	constValue = false;
	if (receiver.kind == ExpressionKind::Comma) {
		return classifyReceiver(*receiver.right, constValue, allowEmit);
	}
	if (receiver.kind == ExpressionKind::Conditional) {
		std::optional<bool> aConst;
		std::optional<bool> bConst;
		const OverloadArgument a = classifyReceiver(*receiver.arguments[0], aConst, allowEmit);
		const OverloadArgument b = classifyReceiver(*receiver.arguments[1], bConst, allowEmit);
		if (!isComputedValue(receiver) && a.kind == OverloadArgument::Kind::Variable
			&& b.kind == OverloadArgument::Kind::Variable) {
			OverloadArgument combined;
			combined.expression = &receiver;
			combined.kind = OverloadArgument::Kind::Variable;
			if (a.inConstant && b.inConstant) {
				combined.inConstant = true;
			} else if (a.inThread && b.inThread) {
				combined.inThread = true;
				combined.changeable = a.changeable && b.changeable;
			}
			return combined;
		}
		if (!aConst || !bConst) {
			constValue.reset();
		} else {
			constValue = *aConst || *bConst
				|| (a.kind == OverloadArgument::Kind::Variable && !a.changeable)
				|| (b.kind == OverloadArgument::Kind::Variable && !b.changeable);
		}
		OverloadArgument value;
		value.expression = &receiver;
		value.kind = OverloadArgument::Kind::Value;
		return value;
	}
	if (!isComputedValue(receiver)) {
		const Expression& root = storeRoot(receiver);
		if (root.kind == ExpressionKind::Comma || root.kind == ExpressionKind::Conditional) {
			return classifyReceiver(root, constValue, allowEmit);
		}
	}
	OverloadArgument argument = classifyArgument(receiver);
	if (argument.kind == OverloadArgument::Kind::Value) {
		constValue = prvalueConstness(receiver, allowEmit);
	}
	return argument;
}

Emitter::ConversionCost Emitter::receiverCost(const OverloadArgument& object, bool constValue,
	const Parameter& parameter) {
	const ConversionCost none;
	const AddressSpace space = parameter.type.addressSpace;
	if (space == AddressSpace::Constant) {
		return object.kind == OverloadArgument::Kind::Variable && object.inConstant
			? ConversionCost { kExact, parameter.type.isConst ? 1 : 0 } : none;
	}
	if (space != AddressSpace::Thread && space != AddressSpace::None) {
		return none;
	}
	if (object.kind == OverloadArgument::Kind::Variable) {
		if (!object.inThread) {
			return none;
		}
		if (parameter.isMutableReference()) {
			return object.changeable ? ConversionCost { kExact, 0 } : none;
		}
		return ConversionCost { kExact, 1 };
	}
	if (parameter.isMutableReference()) {
		return constValue ? none : ConversionCost { kExact, 0 };
	}
	return ConversionCost { kExact, 1 };
}

// How an argument of one type reaches a parameter, per the ranks above. A vector, a matrix or a
// struct converts to nothing else; an enum is an int that converts to no enum but its own.
Emitter::ConversionCost Emitter::conversionCost(const OverloadArgument& argument, const Parameter& parameter) {
	const Type& type = parameter.type;
	const auto exact = [](int qualification) { return ConversionCost { kExact, qualification }; };
	const ConversionCost none;

	// A struct of texture and sampler pointers binds a reference to (or a copy of) the same struct only.
	if (argument.resourceStruct || resourceStructOf(type)) {
		const bool same = argument.resourceStruct && !type.isPointer && !type.arrayLength
			&& argument.resourceStruct == _unit.findStruct(type.namedType)
			&& (!parameter.isReference || parameter.type.addressSpace == AddressSpace::Thread);
		return same ? exact(type.isConst ? 1 : 0) : none;
	}
	if (type.resource != ResourceKind::None) {
		const Binding* binding = argument.kind == OverloadArgument::Kind::Resource ? argument.binding : nullptr;
		return binding && sameResourceType(binding->pointeeMsl, type) ? exact(-1) : none;
	}
	if (type.isPointer || type.arrayLength) {
		const bool buffer = argument.buffer();
		if (buffer) {
			if (!type.isPointer || type.arrayLength || !type.innerArrayLengths.empty()
				|| argument.binding->pointeeMsl.addressSpace != type.addressSpace) {
				return none;
			}
			const Type& given = argument.binding->pointeeMsl;
			const bool canWrite = type.addressSpace == AddressSpace::Device && !type.isConst;
			return given.isAtomic != type.isAtomic || given.enumName != type.enumName
				|| (argument.binding->elementPointer
					? argument.binding->pointeeType != bufferParamTypes(type).first
					: argument.binding->bufferPointeeType != bufferParamTypes(type).second)
				|| (argument.binding->readOnly && canWrite)
				? none : exact(type.isConst && !argument.binding->readOnly ? 1 : 0);
		}
		if (argument.kind != OverloadArgument::Kind::Array) {
			if (argument.expression->kind == ExpressionKind::IntLiteral && argument.expression->intValue == 0) {
				throw CompileError("a literal 0 chooses among overloads one of which takes a pointer; the "
					"null pointer conversion is not lowered yet");
			}
			if (argument.pointerLike) {
				throw CompileError("a pointer argument other than a local array or a whole buffer (&x, a + n "
					"or a pointer into a buffer) chooses among overloads, which is not lowered yet");
			}
			return none;
		}
		// A local array reaches a pointer in its own address space: thread, or threadgroup for one in
		// Workgroup storage, and no other.
		const bool threadgroupArray = argument.binding->storageClass == spirv::StorageClass::Workgroup;
		if ((type.addressSpace == AddressSpace::Threadgroup) != threadgroupArray
			|| type.addressSpace == AddressSpace::Device || type.addressSpace == AddressSpace::Constant) {
			return none;
		}
		return !pointerFit(*argument.binding, type).matches
			|| (argument.binding->readOnly && !type.isConst)
			? none : exact(type.isConst && !argument.binding->readOnly ? 1 : 0);
	}
	if (argument.kind == OverloadArgument::Kind::Array || argument.kind == OverloadArgument::Kind::Resource
		|| argument.pointerLike) {
		if (declaredTypeOf(type) == _boolType) {
			throw CompileError("a pointer or array argument chooses among overloads one of which takes a bool; "
				"the pointer to bool conversion is not lowered yet");
		}
		return none;
	}

	const Id to = declaredTypeOf(type);
	const Id from = _builder.typeOf(argument.value);
	const bool enumArgument = argument.tag && !argument.tag->empty();
	if (parameter.isReference && type.addressSpace == AddressSpace::Constant) {
		// It binds a constant-space place of exactly its type, and nothing else (no conversion
		// makes a temporary in another address space).
		if (argument.kind == OverloadArgument::Kind::Variable && argument.inConstant
			&& isVectorComponent(*argument.expression)) {
			// Apple finds the candidate viable and then errors if it wins; dropping it here could
			// silently pick another overload.
			throw CompileError("an argument that is a component of a constant vector chooses among overloads "
				"one of which takes a constant reference; Apple binds it and errors, which is not modelled");
		}
		// A struct read from a buffer has the buffer's layout, a type of its own: same-named is the same struct.
		const std::string* named = !type.namedType.empty() && !type.isPointer && !type.arrayLength
			? _types.structNameOf(from, nullptr) : nullptr;
		const bool sameType = from == to || (named && *named == type.namedType);
		return argument.kind == OverloadArgument::Kind::Variable && argument.inConstant && sameType
			&& type.enumName == (argument.tag ? *argument.tag : std::string()) ? exact(1) : none;
	}
	if (enumArgument && from != _intType) {
		throw CompileError("an enum whose underlying type is not int chooses among overloads, which is not "
			"lowered yet (it promotes to its own type)");
	}
	if (parameter.isMutableReference()) {
		// A reference names its argument as it is: same type, a non-const local of this function.
		return argument.changeable && from == to
			&& type.enumName == (argument.tag ? *argument.tag : std::string()) ? exact(0) : none;
	}
	const int qualification = parameter.isReference ? 1 : -1;
	// A reference to thread memory cannot bind a variable of another address space.
	if (parameter.isReference && argument.kind == OverloadArgument::Kind::Variable && !argument.inThread
		&& from == to && type.enumName == (argument.tag ? *argument.tag : std::string())) {
		return none;
	}
	if (!type.enumName.empty()) {
		return enumArgument && *argument.tag == type.enumName ? exact(qualification) : none;
	}
	if (!enumArgument && from == to) {
		return exact(qualification);
	}
	// A struct read from a buffer has the buffer's layout, a type of its own: same-named is the same struct.
	if (!type.namedType.empty()) {
		const std::string* named = _types.structNameOf(from, nullptr);
		return named && *named == type.namedType
			&& !(parameter.isReference && argument.kind == OverloadArgument::Kind::Variable && !argument.inThread)
			? exact(qualification) : none;
	}
	const std::optional<ScalarKind> fromKind = _types.scalarKindOf(from);
	if (!fromKind) {
		return none;
	}
	if (enumArgument && *argument.tag == "metal::component") {
		return none;
	}
	if (_types.vectorWidth(to) > 1) {
		return _types.scalarKindOf(_types.componentOf(to)) ? ConversionCost { kSplat, -1 } : none;
	}
	const std::optional<ScalarKind> toKind = _types.scalarKindOf(to);
	if (!toKind) {
		return none;
	}
	return scalarConversionCost(*fromKind, *toKind, enumArgument);
}

Emitter::ConversionCost Emitter::scalarConversionCost(ScalarKind fromKind, ScalarKind toKind,
	bool enumArgument) const {
	const bool promotes = enumArgument || fromKind == ScalarKind::Bool || fromKind == ScalarKind::Char
		|| fromKind == ScalarKind::UChar || fromKind == ScalarKind::Short || fromKind == ScalarKind::UShort;
	return { promotes && toKind == ScalarKind::Int ? kPromotion : kConversion, -1 };
}

// An array parameter's own length is not part of its type (it decays), but the
// lengths inside it are: float m[2][3] takes an array of rows of three.
Emitter::PointerFit Emitter::pointerFit(const Binding& array, const Type& parameter) {
	PointerFit fit;
	fit.element = array.pointeeMsl;
	fit.element.dropOuterDimension();
	fit.shape = fit.element.innerArrayLengths;
	if (fit.element.arrayLength) {
		fit.shape.insert(fit.shape.begin(), *fit.element.arrayLength);
	}
	fit.element.arrayLength.reset();
	fit.element.innerArrayLengths.clear();
	fit.wanted = parameter;
	fit.wanted.isPointer = false;
	fit.wantedShape = fit.wanted.innerArrayLengths;
	fit.wanted.innerArrayLengths.clear();
	fit.matches = declaredTypeOf(fit.element) == declaredTypeOf(fit.wanted)
		&& fit.element.namedType == fit.wanted.namedType && fit.shape == fit.wantedShape;
	return fit;
}

// A call is an edge of the call graph. validateHelpers sees the edges whose callee a name
// identifies; the others are checked here, against the edges emitted so far.
void Emitter::noteCall(const FunctionDecl& callee) {
	_functionCallees[_helper ? _helper : _entryPoint].insert(&callee);
	if (!_helper) {
		return;
	}
	std::vector<const FunctionDecl*> pending { &callee };
	std::set<const FunctionDecl*> seen;
	while (!pending.empty()) {
		const FunctionDecl* at = pending.back();
		pending.pop_back();
		if (at == _helper) {
			throw CompileError("recursive call: \"" + _helper->name + "(" + parameterSignature(*_helper)
				+ ")\" reaches itself through \"" + callee.name + "(" + parameterSignature(callee)
				+ ")\"; SPIR-V for Vulkan forbids recursion (Apple's compiler accepts it)");
		}
		if (seen.insert(at).second) {
			const auto edges = _callEdges.find(at);
			if (edges != _callEdges.end()) {
				pending.insert(pending.end(), edges->second.begin(), edges->second.end());
			}
		}
	}
	_callEdges[_helper].insert(&callee);
}

bool Emitter::returnsVoid(const FunctionDecl& function) const {
	const Type& returned = returnTypeOf(function);
	return !returned.isAuto && returned.scalar == ScalarKind::Void && returned.namedType.empty();
}

// What a function returns: as declared, or for "auto f(...)" as its first return deduced it. A function
// whose return type is not deduced yet answers the auto placeholder.
const Type& Emitter::returnTypeOf(const FunctionDecl& function) const {
	if (function.returnType.isAuto) {
		if (const auto found = _deducedReturns.find(&function); found != _deducedReturns.end()) {
			return found->second;
		}
	}
	return function.returnType;
}

// "auto f(...)" returns the type of the value its first return gives, decayed ([dcl.spec.auto]): the body is
// emitted at the first call, inside the caller's, to learn it, and put after the caller's body. The caller's
// state of emission is set aside meanwhile and put back.
void Emitter::deduceReturnType(HelperFunction& helper) {
	const FunctionDecl& definition = *helper.definition;
	if (!_deducing.insert(&definition).second) {
		throw CompileError("\"" + definition.name + "\" is called in its own body before its return type is "
			"deduced");
	}

	struct Saved {
		std::map<std::string, Binding> bindings;
		std::map<std::string, Binding> fileScopeBound;
		FileScopeView::Stack views;
		std::vector<JumpTarget> jumps;
		bool terminated;
		Id block;
		uint32_t depth;
		const FunctionDecl* helper;
		std::optional<size_t> callerOrderOverride;
		Id pending;
		Id pendingAddress;
		Id functionId;
		spirv::Section section;
		Id builderFunction;
	};
	Saved saved { std::move(_bindings), std::move(_fileScopeBound), std::move(_fileScopeViews),
		std::move(_jumpTargets), _terminated, _currentBlock, _controlDepth, _helper, _callerOrderOverride,
		_pendingObject, _pendingAddress, _functionId, _builder.section(), _builder.currentFunction() };
	_bindings.clear();
	_fileScopeBound.clear();
	_fileScopeViews.clear();
	_jumpTargets.clear();
	_callerOrderOverride.reset();
	_pendingObject = InvalidId;
	_pendingAddress = InvalidId;
	const auto restore = [&] {
		_bindings = std::move(saved.bindings);
		_fileScopeBound = std::move(saved.fileScopeBound);
		_fileScopeViews = std::move(saved.views);
		_jumpTargets = std::move(saved.jumps);
		_terminated = saved.terminated;
		_currentBlock = saved.block;
		_controlDepth = saved.depth;
		_helper = saved.helper;
		_callerOrderOverride = saved.callerOrderOverride;
		_pendingObject = saved.pending;
		_pendingAddress = saved.pendingAddress;
		_functionId = saved.functionId;
		_builder.setSection(saved.section);
		_builder.setCurrentFunction(saved.builderFunction);
		--_nestedHelpers;
		_deducing.erase(&definition);
	};

	const size_t mark = _builder.functionsMark();
	++_nestedHelpers;
	try {
		emitHelper(helper);
	} catch (...) {
		restore();
		throw;
	}
	std::vector<spirv::Instruction> body = _builder.takeFunctionsFrom(mark);
	restore();

	// The function was emitted returning void; its header takes the deduced type now.
	helper.returnType = returnsVoid(definition) ? _voidType : declaredTypeOf(returnTypeOf(definition));
	std::vector<Id> signature { helper.returnType };
	signature.insert(signature.end(), helper.parameterTypes.begin(), helper.parameterTypes.end());
	signature.erase(std::remove(signature.begin() + 1, signature.end(), InvalidId), signature.end());
	const auto slot = _functionTypes.emplace(signature, InvalidId);
	if (slot.second) {
		slot.first->second = _builder.emitDecl(spirv::OpTypeFunction, signature);
	}
	helper.type = slot.first->second;
	if (body.empty() || body.front().opcode != spirv::OpFunction) {
		throw CompileError("internal: the function emitted to deduce the return type of \"" + definition.name
			+ "\" does not start with its header");
	}
	body.front().words[0] = helper.returnType;
	body.front().words[3] = helper.type;
	_builder.setType(body.front().words[1], helper.returnType);
	_deferredFunctions.insert(_deferredFunctions.end(), std::make_move_iterator(body.begin()),
		std::make_move_iterator(body.end()));
}

// The functions emitted while another's body was open, once no body is.
void Emitter::flushDeferredFunctions() {
	if (_nestedHelpers == 0 && !_deferredFunctions.empty()) {
		_builder.appendFunctions(std::move(_deferredFunctions));
		_deferredFunctions.clear();
	}
}

// The type an auto return type deduces from the value a return gives: a scalar, a vector, a matrix or a
// struct, decayed as C++ decays it. A packed vector stays packed (sizeof is Apple's 12 for a
// packed_float3); an enum, an array, a pointer or a resource is refused rather than deduced as something
// close to it.
Type Emitter::deducedTypeOf(const Expression& returned, Id value, const std::string& quoted) {
	const Id type = _builder.typeOf(value);
	const std::string refused = quoted + " is declared auto, and mslc does not deduce its return type from ";
	if (const auto tag = enumOf(returned); tag && !tag->empty()) {
		throw CompileError(refused + "an enum value");
	}
	Type deduced;
	if (const auto kind = _types.scalarKindOf(type)) {
		deduced.scalar = *kind;
	} else if (const Id component = _types.componentOf(type); component != InvalidId && _types.scalarKindOf(component)) {
		deduced.scalar = *_types.scalarKindOf(component);
		deduced.vectorWidth = _types.vectorWidth(type);
	} else if (const TypeTable::MatrixInfo* matrix = _types.matrixInfo(type)) {
		deduced.scalar = matrix->scalar;
		deduced.matrixColumns = matrix->columns;
		deduced.vectorWidth = matrix->rows;
	} else if (bool laidOut = false; const std::string* name = _types.structNameOf(type, &laidOut)) {
		deduced.namedType = *name;
	} else {
		throw CompileError(refused + "a value of this type (an array, a pointer or a resource)");
	}
	if (const std::optional<Type> written = sizeofExpressionType(returned); written && written->isPacked) {
		deduced.isPacked = true;
	}
	return deduced;
}

// A texture or sampler parameter is a pointer to the UniformConstant variable
// the caller's own parameter or sampler is, because Vulkan SPIR-V passes an
// opaque object by reference. Any other parameter is the value it names.
// A struct with an atomic member (directly or through a nested struct) cannot be copied: Apple deletes its
// default and copy constructors, and a copy here would read the atomics as plain values.
bool Emitter::structHoldsAtomic(const std::string& name, int depth) const {
	const StructDecl* decl = _unit.findStruct(name);
	if (!decl || depth > 32) {
		return false;
	}
	return std::any_of(decl->fields.begin(), decl->fields.end(), [&](const StructField& field) {
		return !field.type.isPointer && (field.type.isAtomic
			|| (!field.type.namedType.empty() && structHoldsAtomic(field.type.namedType, depth + 1)));
	});
}

void Emitter::rejectAtomicStructCopy(const Type& type, const std::string& what) const {
	if (!type.isPointer && !type.namedType.empty() && structHoldsAtomic(type.namedType)) {
		throw CompileError(what + " is the struct \"" + type.namedType + "\", which holds an atomic and cannot be "
			"copied (Apple deletes its copy constructor); take a pointer or a non-const reference to it");
	}
}

// An atomic member is read and written only by the atomic functions; Apple rejects "p->n", "p->n = 1" and
// "p->n += 1" (no viable operator, or no conversion from the atomic type).
void Emitter::rejectAtomicMemberUse(const Expression& place) {
	if (place.kind != ExpressionKind::Member && !(place.kind == ExpressionKind::Index && !place.isDereference
			&& place.left->kind != ExpressionKind::Identifier)) {
		return;
	}
	if (const std::optional<Type> type = placeType(place); type && type->isAtomic && !type->isPointer) {
		throw CompileError("the atomic member \"" + (place.kind == ExpressionKind::Member ? place.memberName
			: std::string("element")) + "\" cannot be used as an ordinary value or place; use the atomic functions");
	}
}

Id Emitter::helperParameterType(const Type& type) {
	if (type.resource == ResourceKind::None) {
		return declaredTypeOf(type);
	}

	return _types.pointer(spirv::StorageClass::UniformConstant, resourcePointee(type));
}

Id Emitter::resourcePointee(const Type& type, bool atomic) {
	if (type.isStorageTexture()) {
		return _types.storageImage(type.resource, type.textureAccess, textureSampledKind(type.scalar), atomic);
	}
	return type.isTexture() ? _types.image(type.isFetchedCube() ? ResourceKind::Texture2DArray : type.resource,
		textureSampledKind(type.scalar), type.isDepth, type.isMultisampled) : _types.samplerType();
}

// The variable behind a texture or sampler argument: it has to be a name for a
// texture or sampler of the same kind as the parameter, since there is no
// other way to hold one, and Apple finds no function for any other call.
Id Emitter::resourceArgument(const Expression& argument, const Parameter& parameter,
	const std::string& function) {
	const std::string what = "the argument for parameter \"" + parameter.name + "\" of \"" + function + "\"";
	const std::optional<ResolvedResource> resolved = resourceOf(argument);
	if (!resolved) {
		throw CompileError(what + " has to name a texture or sampler parameter, a sampler declared "
			"in the shader, or a texture or sampler parameter of the calling helper (or its address, for a "
			"pointer parameter)");
	}
	const Binding* binding = &resolved->binding;
	const Type& wanted = parameter.type;
	const std::string spelled = argument.kind == ExpressionKind::Identifier ? "\"" + argument.name + "\""
		: std::string("that argument");
	if (binding->embeddedSampler && (wanted.isPointer || parameter.isReference) && !wanted.isConst) {
		throw CompileError(what + " is a constexpr sampler, which is const, and parameter \"" + parameter.name
			+ "\" is a pointer or reference that is not to const");
	}
	if (!sameResourceType(binding->pointeeMsl, wanted) || resolved->pointer != wanted.isPointer) {
		throw CompileError(what + " is " + spelled + ", which is not a " + typeName(wanted)
			+ (resolved->pointer != wanted.isPointer ? (wanted.isPointer ? " pointer" : "") : ""));
	}

	// The helper samples with an implicit lod, which Vulkan refuses through an
	// unnormalized sampler, and the helper is one function whatever it is given.
	if (binding->unnormalizedSampler) {
		throw CompileError(what + " is a coord::pixel sampler, which a helper function does not take: "
			"Vulkan forbids an implicit-lod lookup through it");
	}

	return binding->id;
}

// The array a pointer parameter is bound to inside the helper: the caller's array of
// the given length, of elements the parameter points at.
Type boundArray(const Type& parameter, uint32_t length) {
	Type array = parameter;
	array.isPointer = false;
	array.addressSpace = AddressSpace::None;
	array.arrayLength = length;
	return array;
}

// The id the function is called by in the scope being emitted, with its type
// declared and its body queued the first time. A function this unit only
// declares is one id for the whole module, so it is declared once.
Id Emitter::helperFunctionId(HelperFunction& helper) {
	const FunctionDecl& definition = *helper.definition;
	// "auto f(...)": emitted here, at its first call, to learn what it returns.
	const bool deduce = returnTypeOf(definition).isAuto;
	if (deduce && !definition.body) {
		throw CompileError("\"" + definition.name + "\" is declared auto with no body here, so there is no "
			"return to deduce its type from");
	}
	if (deduce && _deducing.count(&definition)) {
		throw CompileError("\"" + definition.name + "\" is called in its own body before its return type is "
			"deduced");
	}
	if (helper.type == InvalidId) {
		if (!deduce && !returnsVoid(definition)) {
			rejectAtomicStructCopy(returnTypeOf(definition), "the return type of \"" + definition.name + "\"");
		}
		helper.returnType = deduce || returnsVoid(definition) ? _voidType : declaredTypeOf(returnTypeOf(definition));
		std::vector<Id> signature { helper.returnType };
		for (size_t i = 0; i < definition.parameters.size(); ++i) {
			const Parameter& parameter = definition.parameters[i];
			if ((i < helper.threadgroupVariables.size() && helper.threadgroupVariables[i] != InvalidId)
				|| (i < helper.resourceStructs.size() && helper.resourceStructs[i])) {
				helper.parameterTypes.push_back(InvalidId);
				continue;
			}
			if (resourceStructOf(parameter.type)) {
				throw CompileError("parameter \"" + parameter.name + "\" of \"" + definition.name + "\" is a struct of "
					"texture and sampler pointers, which a function takes only from a call that names one (it is "
					"emitted once per set of descriptors), so \"" + definition.name + "\" is not lowered here");
			}
			if (parameter.type.resource != ResourceKind::None) {
				helper.parameterTypes.push_back(helperParameterType(parameter.type));
			} else if (parameter.type.isPointer
				&& (parameter.type.addressSpace == AddressSpace::Device
					|| parameter.type.addressSpace == AddressSpace::Constant)) {
				// The parameter is a pointer to one element, so p[i] is a byte step
				// from the argument's element 0 or n.
				helper.parameterTypes.push_back(_types.pointer(
					spirv::StorageClass::PhysicalStorageBuffer, bufferParamTypes(parameter.type).first));
			} else {
				helper.parameterTypes.push_back(parameter.type.isPointer
					? _types.pointer(spirv::StorageClass::Function,
						arrayTypeOf(boundArray(parameter.type, helper.arrayLengths[i])))
					: parameter.isMutableReference()
					? _types.pointer(spirv::StorageClass::Function, declaredTypeOf(parameter.type))
					: (rejectAtomicStructCopy(parameter.type, "parameter \"" + parameter.name + "\" of \""
						+ definition.name + "\""), helperParameterType(parameter.type)));
			}
			signature.push_back(helper.parameterTypes.back());
		}

		// One OpTypeFunction per distinct signature: a duplicate fails validation.
		const auto slot = _functionTypes.emplace(signature, InvalidId);
		if (slot.second) {
			slot.first->second = _builder.emitDecl(spirv::OpTypeFunction, signature);
		}

		helper.type = slot.first->second;
	}

	const auto slot = helper.ids.emplace(helperScope(helper), InvalidId);
	if (slot.second) {
		slot.first->second = _builder.nextId();
		if (deduce) {
			const Id id = slot.first->second;
			deduceReturnType(helper);
			return id;
		}
		_helperQueue.push_back(&helper);
	}

	return slot.first->second;
}

// A helper with a body is emitted once per stage that reaches it, or once per entry point
// when it names a file-scope sampler or declares a constexpr one, which is that entry point's own variable. One the unit
// only declares, and one a library exports, belong to no stage.
std::pair<Stage, const FunctionDecl*> Emitter::helperScope(const HelperFunction& helper) const {
	if (!helper.definition->body) {
		return { Stage::None, nullptr };
	}
	return { _entryPoint->stage, _samplerDependent.count(helper.definition) ? _entryPoint : nullptr };
}

// A default names file-scope entities only, so its identifiers (not a callee's) are looked up there: a local of the
// caller's with the same name must not be found.
static void bindToFileScope(Expression& expression) {
	if (expression.kind == ExpressionKind::Identifier) {
		expression.fileScope = true;
	}
	if (expression.left) {
		if (!(expression.kind == ExpressionKind::Call && expression.left->kind == ExpressionKind::Identifier)) {
			bindToFileScope(*expression.left);
		}
	}
	if (expression.right) {
		bindToFileScope(*expression.right);
	}
	for (const ExpressionPtr& argument: expression.arguments) {
		bindToFileScope(*argument);
	}
	for (const InitializerElement& element: expression.elements) {
		bindToFileScope(*element.value);
	}
}

namespace {

struct CallerOrderGuard {
	std::optional<size_t>& slot;
	std::optional<size_t> saved;
	CallerOrderGuard(std::optional<size_t>& slot, size_t order) : slot(slot), saved(slot) { slot = order; }
	~CallerOrderGuard() { slot = saved; }
	CallerOrderGuard(const CallerOrderGuard&) = delete;
	CallerOrderGuard& operator=(const CallerOrderGuard&) = delete;
};

} // namespace

// An unevaluated sizeof inside a default argument may name parameters up to and including the parameter
// itself at the declaration that wrote the default, which may differ from the definition's names and are
// not in the caller's scope when the call supplies the default.
void Emitter::foldDefaultSizeof(Expression& expression, const Parameter& target, const FunctionDecl& definition,
	size_t parameterIndex) {
	if (expression.kind == ExpressionKind::Sizeof && expression.left) {
		struct ScopeGuard {
			std::map<std::string, Binding>& bindings;
			const FunctionDecl*& helper;
			std::map<std::string, Binding> savedBindings;
			const FunctionDecl* savedHelper;
			~ScopeGuard() {
				bindings = std::move(savedBindings);
				helper = savedHelper;
			}
		} guard{ _bindings, _helper, std::move(_bindings), _helper };
		_bindings.clear();
		FunctionDecl scopeDecl;
		scopeDecl.order = target.defaultOrder;
		if (target.defaultParameters) {
			for (const auto& [name, type]: *target.defaultParameters) {
				Parameter parameter;
				parameter.name = name;
				parameter.type = type;
				scopeDecl.parameters.push_back(std::move(parameter));
			}
		} else {
			for (size_t i = 0; i <= parameterIndex && i < definition.parameters.size(); ++i) {
				scopeDecl.parameters.push_back(definition.parameters[i]);
			}
		}
		_helper = &scopeDecl;
		for (const Parameter& parameter: scopeDecl.parameters) {
			if (parameter.name.empty()) {
				continue;
			}
			Binding bound;
			bound.pointeeMsl = parameter.type;
			_bindings[parameter.name] = std::move(bound);
		}
		const uint64_t bytes = sizeofOperand(*expression.left);
		expression.kind = ExpressionKind::IntLiteral;
		expression.intKind = ScalarKind::ULong;
		expression.isSizeof = true;
		expression.intValue = bytes;
		expression.left.reset();
		return;
	}
	if (expression.left) {
		foldDefaultSizeof(*expression.left, target, definition, parameterIndex);
	}
	if (expression.right) {
		foldDefaultSizeof(*expression.right, target, definition, parameterIndex);
	}
	for (const ExpressionPtr& argument: expression.arguments) {
		foldDefaultSizeof(*argument, target, definition, parameterIndex);
	}
	for (const InitializerElement& element: expression.elements) {
		foldDefaultSizeof(*element.value, target, definition, parameterIndex);
	}
}

ExpressionPtr Emitter::takeDefaultArguments(const Expression& call, const FunctionDecl& definition, size_t objects,
	std::vector<Id>& prepared) {
	if (call.arguments.size() + objects >= definition.parameters.size()) {
		return nullptr;
	}
	// The call tree is shared by every emission of it, so the completed call is a copy of this emission's.
	ExpressionPtr completed = cloneExpression(call);
	while (completed->arguments.size() + objects < definition.parameters.size()) {
		const size_t parameterIndex = completed->arguments.size() + objects;
		const Parameter& missing = definition.parameters[parameterIndex];
		if (!missing.defaultValue) {
			throw CompileError("call to \"" + definition.name + "\" leaves out the parameter \"" + missing.name
				+ "\", whose default argument is not known here");
		}
		const CallerOrderGuard orderGuard(_callerOrderOverride, missing.defaultOrder);
		completed->arguments.push_back(cloneExpression(*missing.defaultValue));
		foldDefaultSizeof(*completed->arguments.back(), missing, definition, parameterIndex);
		bindToFileScope(*completed->arguments.back());
		if (!prepared.empty()) {
			prepared.push_back(emitExpression(*completed->arguments.back()));
		}
	}
	return completed;
}

// Arguments are evaluated left to right and converted to the parameter types.
// Resource arguments retain their caller's identity, including writes.
Id Emitter::emitHelperCall(const Expression& written, HelperFunction& generic, const Expression* receiver,
	const std::vector<Id>& chosenPrepared) {
	checkOperatorCallee(written, generic);
	const FunctionDecl& definition = *generic.definition;
	std::vector<Id> prepared = chosenPrepared;
	const ExpressionPtr completed = takeDefaultArguments(written, definition, receiver ? 1 : 0, prepared);
	const Expression& call = completed ? *completed : written;
	noteCall(definition);
	if (definition.returnsReference) {
		_referenceCalls.insert(&written);
	}
	// The scan before emission does not follow argument-dependent lookup or template instances, so a
	// caller it did not mark would share one body between entry points and call the first one's sampler. With
	// one entry point there is no other to share it with.
	if (_helper && _entryPoints.size() > 1 && _samplerDependent.count(&definition)
		&& !_samplerDependent.count(_helper)) {
		throw CompileError("\"" + _helper->name + "\" reaches \"" + definition.name + "\", which names a "
			"file-scope sampler or declares a constexpr one, only through argument-dependent lookup or a template instance; pass the sampler "
			"as a parameter or call it by a qualified name");
	}
	std::vector<Id> arrays(definition.parameters.size(), InvalidId);
	HelperFunction& helper = pointerSpecialisation(call, generic, receiver ? 1 : 0, arrays);

	std::vector<uint32_t> operands { helperFunctionId(helper) };
	std::vector<std::pair<Id, Id>> copyOuts;
	std::vector<std::optional<StdlibOperand>> argumentOperands(call.arguments.size());
	const auto stdlibArgumentOperand = [&](Id type) -> std::optional<StdlibOperand> {
		const uint32_t width = _types.vectorWidth(type);
		if (const auto scalar = _types.scalarKindOf(width > 1 ? _types.componentOf(type) : type)) {
			return StdlibOperand{*scalar, width};
		}
		return std::nullopt;
	};
	const size_t first = receiver ? 1 : 0;
	rejectAliasedReferenceArguments(call, definition, first, receiver);
	const bool isAssignOp = isAssignmentOperatorCall(written);
	const auto evaluateArgument = [&](size_t i) -> std::optional<Id> {
		const Parameter& parameter = definition.parameters[first + i];
		std::optional<CallerOrderGuard> orderGuard;
		if (i >= written.arguments.size()) {
			orderGuard.emplace(_callerOrderOverride, parameter.defaultOrder);
		}
		if (first + i < helper.resourceStructs.size() && helper.resourceStructs[first + i]) {
			return std::nullopt;
		}
		if (parameter.type.resource != ResourceKind::None) {
			return resourceArgument(*call.arguments[i], parameter, definition.name);
		}
		if (parameter.type.isPointer) {
			return helper.parameterTypes[first + i] != InvalidId
				? std::optional<Id>(arrays[first + i]) : std::nullopt;
		}
		if (parameter.isReference && parameter.type.addressSpace == AddressSpace::Constant) {
			const Id value = constantReferenceArgument(*call.arguments[i], parameter, definition.name, i + 1,
				prepared.empty() ? InvalidId : prepared[i]);
			if (parameter.type.enumName.empty()) {
				argumentOperands[i] = stdlibArgumentOperand(_builder.typeOf(value));
			}
			return convertImplicit(value, helper.parameterTypes[first + i]);
		}
		if (parameter.isMutableReference()) {
			const Id ref = referenceArgument(*call.arguments[i], parameter, definition.name, i + 1, copyOuts);
			// An enum-typed parameter is an exact match for an enum argument, which beats the
			// int promotion a library signature would need; leaving no operand reads as no
			// match, same as any other type the library's signatures do not model.
			if (parameter.type.enumName.empty()) {
				argumentOperands[i] = stdlibArgumentOperand(valueTypeAt(ref));
			}
			return ref;
		}
		requireEnumValue(parameter.type.enumName, *call.arguments[i],
			"argument " + std::to_string(i + 1) + " of the call to \"" + definition.name + "\"");
		const Id value = prepared.empty() ? emitExpression(*call.arguments[i]) : prepared[i];
		if (parameter.type.enumName.empty()) {
			argumentOperands[i] = stdlibArgumentOperand(_builder.typeOf(value));
		}
		try {
			return convertImplicit(value, helper.parameterTypes[first + i]);
		} catch (const CompileError& error) {
			throw CompileError("argument " + std::to_string(i + 1) + " of the call to \""
				+ definition.name + "\" cannot be converted to the parameter type "
				+ typeName(definition.parameters[first + i].type) + ": " + error.what());
		}
	};
	if (first && !validMemberReceiver(definition, *receiver)) {
		throw CompileError(definition.parameters[0].type.addressSpace == AddressSpace::Constant
			? "the member function \"" + definition.name + "\" is marked constant, and the object is not in the constant address space"
			: "the member function \"" + definition.name + "\" is called on an object in device, constant or threadgroup memory, "
				"which Apple rejects (mark it constant, or copy the object to a local first)");
	}
	// C++17 sequences the RHS of = and op= before the LHS (receiver or first parameter), for every receiver kind.
	std::optional<Id> assignRhs;
	if (isAssignOp && first == 1 && call.arguments.size() == 1) {
		assignRhs = evaluateArgument(0);
	}
	if (first) {
		if (definition.parameters[0].isMutableReference()) {
			// A non-const member function writes the object it is called on, so "this" is a reference
			// parameter: the receiver goes the way a non-const reference argument does (the variable's own
			// pointer, or a temporary copied back after the call).
			const auto pure = [](const auto& self, const Expression& e) -> bool {
				switch (e.kind) {
					case ExpressionKind::Identifier: case ExpressionKind::IntLiteral: case ExpressionKind::BoolLiteral:
					case ExpressionKind::FloatLiteral: return true;
					case ExpressionKind::Member: return self(self, *e.left);
					case ExpressionKind::Index:
						return self(self, *e.left) && std::all_of(e.arguments.begin(), e.arguments.end(),
							[&](const ExpressionPtr& a) { return self(self, *a); });
					case ExpressionKind::Binary: return self(self, *e.left) && self(self, *e.right);
					case ExpressionKind::Unary:
						return (e.unaryOperator == UnaryOperator::Negate || e.unaryOperator == UnaryOperator::Plus
							|| e.unaryOperator == UnaryOperator::Not || e.unaryOperator == UnaryOperator::BitNot)
							&& self(self, *e.left);
					default: return false;
				}
			};
			// A call that returns a struct by value is a prvalue, which a non-const member function may be called
			// on: it works on a temporary that nothing reads again. One that returns a reference names the object
			// it refers to, which is not lowered (the call returns a copy of it).
			if (receiverIsStructCall(*receiver)) {
				std::optional<bool> constReceiver;
				classifyReceiver(*receiver, constReceiver);
				if (constReceiver && *constReceiver) {
					throw CompileError("the member function \"" + definition.name
						+ "\" is not const, and the object it is called on is const");
				}
				const Id object = _pendingObject != InvalidId ? _pendingObject : emitExpression(*receiver);
				_pendingObject = InvalidId;
				_pendingAddress = InvalidId;
				const Expression* tail = receiver;
				while (tail->kind == ExpressionKind::Comma) {
					tail = tail->right.get();
				}
				const Expression* node = operatorCall(*tail) ? operatorCall(*tail) : tail;
				if (_referenceCalls.count(node)) {
					throw CompileError("the member function \"" + definition.name + "\" is not const, and the object it "
						"is called on is the result of a call that returns a reference, which is not lowered (the call "
						"returns a copy); name the object with a variable first");
				}
				const Id type = declaredTypeOf(definition.parameters[0].type);
				const Id temporary = _builder.emitDeclTyped(spirv::OpVariable,
					_types.pointer(spirv::StorageClass::Function, type),
					{ static_cast<uint32_t>(spirv::StorageClass::Function) });
				_builder.emit(spirv::OpStore, { temporary, convertImplicit(object, type) });
				operands.push_back(temporary);
			} else {
				const Expression* place = receiver;
				while (place->kind == ExpressionKind::Comma) {
					if (_pendingObject == InvalidId) {
						emitExpression(*place->left);
					}
					place = place->right.get();
				}
				if (place->kind == ExpressionKind::Conditional) {
					throw CompileError("calling non-const member function \"" + definition.name
						+ "\" on a conditional expression is not lowered yet");
				}
				if ((place->kind != ExpressionKind::Identifier && place->kind != ExpressionKind::Index
						&& place->kind != ExpressionKind::Member) || bindsTemporary(*place)) {
					throw CompileError("the member function \"" + definition.name + "\" is not const, and the object it is "
						"called on is a temporary, which cannot bind its \"this\" as a reference");
				}
				// When findHelper already loaded the receiver to find its struct, naming it again as a place
				// would run a side-effecting index twice.
				if (_pendingObject != InvalidId && !pure(pure, *place)) {
					throw CompileError("the object \"" + definition.name + "\" writes is named by an expression with a "
						"side effect, which is not lowered; name it with a variable first");
				}
				_pendingObject = InvalidId;
				const Id preAddress = std::exchange(_pendingAddress, InvalidId);
				operands.push_back(referenceArgument(*place, definition.parameters[0], definition.name, 0,
					copyOuts, preAddress));
			}
		} else {
			const Id object = _pendingObject != InvalidId ? _pendingObject : emitExpression(*receiver);
			_pendingObject = InvalidId;
			_pendingAddress = InvalidId;
			operands.push_back(convertImplicit(object, helper.parameterTypes[0]));
		}
	}
	if (isAssignOp && first == 1 && call.arguments.size() == 1) {
		if (assignRhs) {
			operands.push_back(*assignRhs);
		}
	} else if (isAssignOp && first == 0 && call.arguments.size() == 2) {
		const std::optional<Id> rhs = evaluateArgument(1);
		if (const std::optional<Id> lhs = evaluateArgument(0)) {
			operands.push_back(*lhs);
		}
		if (rhs) {
			operands.push_back(*rhs);
		}
	} else {
		for (size_t i = 0; i < call.arguments.size(); ++i) {
			if (const std::optional<Id> arg = evaluateArgument(i)) {
				operands.push_back(*arg);
			}
		}
	}

	// The standard library's overloads compete with this function where its names are
	// visible beside it. Where its parameters are one of theirs, Apple never calls it
	// alone (ambiguous, or another library overload wins); where the arguments are exactly
	// one of theirs, that one wins or ties.
	std::set<std::string> stdlibBeside = call.left->stdlibBeside;
	if (!receiver && definition.name.compare(0, stdlibPrefix.size(), stdlibPrefix) == 0 && !isMemberName(definition.name)) {
		stdlibBeside.insert(definition.name.substr(stdlibPrefix.size()));
	}
	if (!stdlibBeside.empty()) {
		std::vector<std::optional<StdlibOperand>> parameterOperands;
		for (const Parameter& parameter: definition.parameters) {
			parameterOperands.push_back(stdlibOperand(parameter));
		}
		for (const std::string& stdlibName: stdlibBeside) {
			if (isStdlibSignature(stdlibName, parameterOperands) || isStdlibSignature(stdlibName, argumentOperands)) {
				throw CompileError("the call to \"" + definition.name + "\" also matches the standard library's \""
					+ stdlibName + "\", which is visible beside it; Apple resolves the two by overload, which mslc "
					"does not model");
			}
		}
	}

	const Id result = _builder.emitTyped(spirv::OpFunctionCall, helper.returnType, operands);
	for (const auto& [place, temporary]: copyOuts) {
		const Id type = valueTypeAt(place);
		_builder.emit(spirv::OpStore, { place, loadFrom(temporary, type) });
	}
	return result;
}

// Whether an expression is a device or constant pointer into a buffer that
// bufferPointerArgument lowers: a buffer, a pointer parameter or local, &b[i], a
// step p + n or p - n, or a conditional of two of those.
bool Emitter::pointerForm(const Expression& expression) {
	if (expression.kind == ExpressionKind::Identifier) {
		if (expression.fileScope) {
			return false;
		}
		const auto binding = _bindings.find(expression.name);
		return binding != _bindings.end()
			&& (binding->second.elementPointer
				|| (binding->second.isPointer && binding->second.isBuffer
					&& binding->second.bufferPointeeType != InvalidId));
	}
	if (expression.kind == ExpressionKind::Construct && expression.isPointerCast) {
		return expression.arguments.size() == 1;
	}
	if (expression.kind == ExpressionKind::Unary
		&& expression.unaryOperator == UnaryOperator::AddressOf) {
		const Expression& element = *expression.left;
		return element.kind == ExpressionKind::Index && !element.isDereference
			&& element.left->kind == ExpressionKind::Identifier
			&& element.arguments.size() == 1
			&& pointerForm(*element.left);
	}
	if (expression.kind == ExpressionKind::Unary && isStep(expression.unaryOperator)) {
		// p++, ++p, p-- and --p on a pointer local: the value is the pointer before or after the step.
		const Expression& operand = *expression.left;
		if (operand.kind != ExpressionKind::Identifier || operand.fileScope) {
			return false;
		}
		const auto binding = _bindings.find(operand.name);
		return binding != _bindings.end() && binding->second.pointerVariable;
	}
	if (expression.kind == ExpressionKind::Binary
		&& (expression.binaryOperator == BinaryOperator::Add
			|| expression.binaryOperator == BinaryOperator::Subtract)) {
		return (pointerForm(*expression.left) && !pointerForm(*expression.right))
			|| (expression.binaryOperator == BinaryOperator::Add
				&& pointerForm(*expression.right) && !pointerForm(*expression.left));
	}
	if (expression.kind == ExpressionKind::Conditional) {
		return pointerForm(*expression.arguments[0]) && pointerForm(*expression.arguments[1]);
	}
	return false;
}

// The buffer or pointer binding a pointer expression starts from.
const Binding* Emitter::pointerRoot(const Expression& expression) {
	switch (expression.kind) {
		case ExpressionKind::Identifier: {
			const auto binding = _bindings.find(expression.name);
			return binding == _bindings.end() ? nullptr : &binding->second;
		}
		case ExpressionKind::Unary:
			return isStep(expression.unaryOperator) ? pointerRoot(*expression.left)
				: pointerRoot(*expression.left->left);
		case ExpressionKind::Conditional:
			return pointerRoot(*expression.arguments[0]);
		case ExpressionKind::Construct:
			return expression.isPointerCast ? castRoot(expression) : nullptr;
		case ExpressionKind::Binary:
			return pointerRoot(pointerForm(*expression.left) ? *expression.left : *expression.right);
		default:
			return nullptr;
	}
}

// The pointee a C-style pointer cast names, bound as a helper's pointer parameter of that type is.
// Casting const away is C++'s to allow, so the target's own const decides whether it can write.
const Binding* Emitter::castRoot(const Expression& cast) {
	const auto known = _castRoots.find(&cast);
	if (known != _castRoots.end()) {
		return &known->second;
	}
	const Type& target = *cast.constructType;
	if (target.isAtomic || (target.scalar == ScalarKind::Bool && target.namedType.empty())
		|| (!target.namedType.empty() && !_unit.findStruct(target.namedType))
		|| target.isMatrix()) {
		throw CompileError("a cast to " + typeName(target) + " is not lowered: its pointee is an atomic, "
			"a bool, a matrix or not a struct, scalar or vector");
	}
	Binding bound;
	bound.pointeeType = bufferParamTypes(target).first;
	bound.isPointer = true;
	bound.storageClass = spirv::StorageClass::PhysicalStorageBuffer;
	bound.structType = target.namedType.empty() ? nullptr : _unit.findStruct(target.namedType);
	bound.elementPointer = true;
	bound.readOnly = target.isConst || target.addressSpace == AddressSpace::Constant;
	bound.pointeeMsl = target;
	bound.pointeeMsl.isPointer = false;
	bound.pointeeMsl.isConst = false;
	return &_castRoots.emplace(&cast, std::move(bound)).first->second;
}

// The address a C-style cast to a device or constant pointer holds, as a pointer to the target's
// storage form. A pointer operand keeps its address (Apple refuses a change of address space), an
// integer operand is the address itself.
Id Emitter::pointerCastValue(const Expression& cast) {
	const Binding& to = *castRoot(cast);
	const Type& target = *cast.constructType;
	const Expression& operand = *cast.arguments[0];
	const bool packed = to.pointeeMsl.isPacked;
	const Id storage = packed
		? _types.packedStorage(to.pointeeMsl.scalar, to.pointeeMsl.vectorWidth)
		: to.pointeeType;
	const Id pointerType = _types.pointer(spirv::StorageClass::PhysicalStorageBuffer, storage);

	if (pointerForm(operand)) {
		const Binding& from = *pointerRoot(operand);
		if (from.pointeeMsl.addressSpace != target.addressSpace) {
			throw CompileError("a cast from a pointer in the " + std::string(addressSpaceName(from.pointeeMsl.addressSpace))
				+ " address space to one in the " + addressSpaceName(target.addressSpace)
				+ " one converts between mismatching address spaces, which Metal rejects");
		}
		Parameter source;
		source.type = from.pointeeMsl;
		source.type.isPointer = true;
		source.type.isConst = true;
		source.name = "cast operand";
		const Id address = bufferPointerArgument(operand, source, "the operand of a pointer cast");
		return _builder.emitTyped(spirv::OpBitcast, pointerType, { address });
	}

	const Id value = emitExpression(operand);
	const Id valueType = _builder.typeOf(value);
	const std::optional<ScalarKind> valueKind = _types.scalarKindOf(valueType);
	if (!valueKind || _types.vectorWidth(valueType) != 1 || !isIntegerKind(*valueKind)
		|| *valueKind == ScalarKind::Bool) {
		throw CompileError("the operand of a pointer cast is neither a pointer into a buffer nor a scalar "
			"integer, so mslc has no address to read it as");
	}
	const Id u64 = _types.scalar(ScalarKind::ULong);
	return _builder.emitTyped(spirv::OpConvertUToPtr, pointerType, { convert(value, valueType, u64) });
}

// The pointer a binding holds: a helper's parameter is the value itself, and a
// local is a variable that holds one.
Id Emitter::pointerValueOf(const Binding& binding) {
	if (!binding.pointerVariable) {
		return binding.id;
	}
	return _builder.emitTyped(spirv::OpLoad,
		_types.pointer(spirv::StorageClass::PhysicalStorageBuffer, binding.pointeeType), { binding.id });
}

// A device or constant pointer argument is a pointer to one element the
// helper can index: a whole buffer named by an entry point's parameter or by
// the calling helper's own pointer parameter, &b[i], or pointer arithmetic
// p + n, n + p and p - n over one of those. Pointer values copied, compared
// or kept in a local, and pointers to members (&b[i].m), are not names the
// helper's parameter can hold, so each is refused.
Id Emitter::bufferPointerArgument(const Expression& argument, const Parameter& parameter,
	const std::string& what) {
	const std::string space = addressSpaceName(parameter.type.addressSpace);
	if (argument.kind == ExpressionKind::Conditional) {
		// Both arms are evaluated and one is selected as a 64-bit address, which
		// is how a pointer is chosen without a variable pointer.
		const std::function<bool(const Expression&)> pure = [&](const Expression& arm) {
			switch (arm.kind) {
				case ExpressionKind::Identifier: return true;
				case ExpressionKind::Unary:
					return !isStep(arm.unaryOperator) && pure(*arm.left->left)
						&& isSafeToEvaluateUnchosen(*arm.left->arguments[0]);
				case ExpressionKind::Binary:
					return pointerForm(*arm.left) ? pure(*arm.left) && isSafeToEvaluateUnchosen(*arm.right)
						: pure(*arm.right) && isSafeToEvaluateUnchosen(*arm.left);
				case ExpressionKind::Conditional:
					return isSafeToEvaluateUnchosen(*arm.left) && pure(*arm.arguments[0]) && pure(*arm.arguments[1]);
				default: return false;
			}
		};
		if (!pure(*argument.arguments[0]) || !pure(*argument.arguments[1])) {
			throw CompileError(what + " is a conditional whose arms have side effects or can trap; "
				"mslc evaluates both arms of a pointer conditional, so it is not lowered");
		}
		const Id condition = emitCondition(*argument.left);
		const Id first = bufferPointerArgument(*argument.arguments[0], parameter, what);
		const Id second = bufferPointerArgument(*argument.arguments[1], parameter, what);
		const Id u64 = _types.scalar(ScalarKind::ULong);
		const Id chosen = _builder.emitTyped(spirv::OpSelect, u64, { condition,
			_builder.emitTyped(spirv::OpConvertPtrToU, u64, { first }),
			_builder.emitTyped(spirv::OpConvertPtrToU, u64, { second }) });
		return _builder.emitTyped(spirv::OpConvertUToPtr, _builder.typeOf(first), { chosen });
	}
	// The buffer the pointer is taken from, and how far into it the element
	// sits: a bare name with no offset, an &b[i] address, or an arithmetic
	// step over one of those.
	const Binding* root = nullptr;
	const Expression* offset = nullptr;
	Id base = InvalidId;
	bool negate = false;
	const auto isPointerForm = [this](const Expression& expression) { return pointerForm(expression); };
	std::function<void(const Expression&)> resolve = [&](const Expression& expression) {
		if (expression.kind == ExpressionKind::Identifier) {
			if (expression.fileScope) {
				// A file-scope object is a constant, a sampler or a struct, never a
				// buffer; without this a "::data" spelled past a kernel buffer of the
				// same name would silently bind the buffer, because this path never
				// calls emitExpression's file-scope correction.
				throw CompileError(what + " is \"" + expression.name + "\", which names a "
					+ "file-scope object, and a file-scope object is not a buffer; parameter \""
					+ parameter.name + "\" is a pointer in the " + space + " address space "
					+ "and takes one");
			}
			const auto binding = _bindings.find(expression.name);
			if (binding == _bindings.end()) {
				throw CompileError(what + " is \"" + expression.name + "\", which is not a "
					+ "buffer or a pointer; parameter \"" + parameter.name + "\" is a pointer "
					+ "in the " + space + " address space and takes one");
			}
			if (binding->second.elementPointer) {
				// A pointer parameter of the calling helper, already at an element.
				root = &binding->second;
				return;
			}
			if (!binding->second.isPointer || !binding->second.isBuffer
				|| binding->second.bufferPointeeType == InvalidId) {
				throw CompileError(what + " is \"" + expression.name + "\", which is not a buffer; "
					+ "parameter \"" + parameter.name + "\" is a pointer in the " + space
					+ " address space and takes one");
			}
			root = &binding->second;
			return;
		}
		if (expression.kind == ExpressionKind::Construct && expression.isPointerCast) {
			// (device T*)operand: the operand's address read as a pointer to T.
			base = pointerCastValue(expression);
			root = castRoot(expression);
			return;
		}
		if (expression.kind == ExpressionKind::Unary && isStep(expression.unaryOperator)) {
			const Binding* variable = findBinding(*expression.left);
			if (variable->pointerConst) {
				throw CompileError("cannot step the pointer \"" + expression.left->name + "\", which is const");
			}
			Expression one;
			one.kind = ExpressionKind::IntLiteral;
			one.intValue = 1;
			one.line = expression.line;
			const Id before = pointerValueOf(*variable);
			const Id after = pointerStep(*variable, InvalidId, &one,
				expression.unaryOperator == UnaryOperator::PreDecrement
					|| expression.unaryOperator == UnaryOperator::PostDecrement);
			_builder.emit(spirv::OpStore, { variable->id, after });
			root = variable;
			base = expression.unaryOperator == UnaryOperator::PostIncrement
				|| expression.unaryOperator == UnaryOperator::PostDecrement ? before : after;
			return;
		}
		if (expression.kind == ExpressionKind::Unary
			&& expression.unaryOperator == UnaryOperator::AddressOf) {
			// &b[i]: the address of one element of a whole buffer. A pointer to a
			// member (&b[i].m) has no stride of its own to walk later, and &p on a
			// pointer is a pointer to a pointer, so neither is lowered.
			const Expression& element = *expression.left;
			if (element.kind != ExpressionKind::Index || element.isDereference
				|| element.left->kind != ExpressionKind::Identifier
				|| element.arguments.size() != 1) {
				throw CompileError(what + " is & of something that is not a whole buffer or one "
					+ "of its elements; &b[i] is the form a pointer argument takes, and &b[i].m "
					+ "is not lowered yet");
			}
			resolve(*element.left);
			if (offset) {
				throw CompileError(what + " is & of an element of something that is already an "
					+ "addressed element, which is not lowered yet");
			}
			offset = element.arguments[0].get();
			return;
		}
		if (expression.kind == ExpressionKind::Binary
			&& (expression.binaryOperator == BinaryOperator::Add
				|| expression.binaryOperator == BinaryOperator::Subtract)) {
			// p + n, n + p and p - n: a step from a pointer the forms above name.
			if (!isPointerForm(*expression.left) && !isPointerForm(*expression.right)) {
				throw CompileError(what + " is arithmetic on a pointer mslc does not lower; "
					+ "a pointer plus or minus an integer is the form that is lowered");
			}
			const bool leftIsPointer = isPointerForm(*expression.left);
			const Expression* pointerSide = leftIsPointer
				? expression.left.get() : expression.right.get();
			const Expression* integerSide = leftIsPointer
				? expression.right.get() : expression.left.get();
			if (!leftIsPointer
				&& expression.binaryOperator != BinaryOperator::Add) {
				throw CompileError(what + " subtracts a pointer from an integer, which is not "
					+ "lowered; p - n is the form that is lowered");
			}
			negate = expression.binaryOperator == BinaryOperator::Subtract;
			if (pointerSide->kind != ExpressionKind::Identifier) {
				// A step from a step, or from a conditional: the inner pointer is a value.
				base = bufferPointerArgument(*pointerSide, parameter, what);
				root = pointerRoot(*pointerSide);
				offset = integerSide;
				return;
			}
			resolve(*pointerSide);
			if (offset) {
				throw CompileError(what + " steps a pointer that is already at an element of a "
					+ "buffer, which is not lowered yet; step from &b[0] or the buffer itself");
			}
			offset = integerSide;
			return;
		}
		throw CompileError(what + " is not a form that names a buffer or one of its elements; "
			+ "a whole buffer, &b[i] or p + n is what a pointer parameter takes");
	};
	resolve(argument);

	if (root->pointeeMsl.addressSpace != parameter.type.addressSpace) {
		throw CompileError(what + " is in the "
			+ addressSpaceName(root->pointeeMsl.addressSpace) + " address space, but "
			+ "parameter \"" + parameter.name + "\" takes a pointer in the " + space
			+ " one, and Metal does not convert between address spaces");
	}
	// The pointee has to be the type the parameter names, as the source spells it
	// and as it is laid out: an atomic_uint buffer and a uint one share a block
	// struct, an enum and its underlying type share the scalar, and a float3
	// buffer and a packed_float3 one share a vector type but stride 16 and 12.
	// Ordinary loads and stores through the parameter would read or write the
	// wrong thing, so only a difference in const qualification is allowed.
	const Type& given = root->pointeeMsl;
	if (given.isAtomic != parameter.type.isAtomic || given.enumName != parameter.type.enumName
		|| (root->elementPointer
			? root->pointeeType != bufferParamTypes(parameter.type).first
			: root->bufferPointeeType != bufferParamTypes(parameter.type).second)) {
		throw CompileError(what + " is a buffer of " + typeName(given) + ", and parameter \""
			+ parameter.name + "\" points at " + typeName(parameter.type)
			+ ", which is not the same element type");
	}
	// A constant-space pointer can never write, so a read-only buffer binds it;
	// only a device pointer that is not const could change a const buffer.
	const bool canWrite = parameter.type.addressSpace == AddressSpace::Device
		&& !parameter.type.isConst;
	if (root->readOnly && canWrite) {
		throw CompileError(what + " is const, and parameter \"" + parameter.name
			+ "\" is a pointer that can change it");
	}

	// The value: a pointer to the element the helper starts at. A pointer
	// parameter of the calling helper is the value itself; a whole buffer's
	// pointer is stepped to element 0 of its runtime array, and &b[i] and
	// p + n step it further, in bytes.
	if (root->elementPointer && !offset && base == InvalidId) {
		return pointerValueOf(*root);
	}
	return pointerStep(*root, base, offset, negate);
}

// The pointer to the element a step from root reaches: from base, from the
// pointer root holds, or from element 0 of a whole buffer, and offset elements
// further when there is one.
Id Emitter::pointerStep(const Binding& root, Id base, const Expression* offset, bool negate) {
	const bool packed = root.pointeeMsl.isPacked;
	const bool bytes = _types.isBool(root.pointeeType);
	const Id pointee = packed
		? _types.packedStorage(root.pointeeMsl.scalar, root.pointeeMsl.vectorWidth)
		: bytes ? _types.boolStorage(root.pointeeType) : root.pointeeType;
	Id stepped = base != InvalidId
		? base
		: root.elementPointer
		? pointerValueOf(root)
		: _builder.emitTyped(spirv::OpAccessChain,
			_types.pointer(spirv::StorageClass::PhysicalStorageBuffer, pointee),
			{ bufferBase(root), constantU32(0), constantU32(0) });
	if (offset) {
		stepped = elementStep(stepped, *offset, pointee,
			_types.blockStride(root.pointeeType, packed), negate);
	}
	if (packed) {
		return packedVectorAddress(stepped, root.pointeeType);
	}
	if (bytes) {
		return boolAddress(stepped, root.pointeeType);
	}
	return stepped;
}

// A thread pointer parameter takes a local array of its element type. Vulkan
// without VariablePointers cannot index a pointer to an element by a run-time
// value, so the helper is emitted once per list of array lengths and its
// parameter is a pointer to the whole array, which p[i] indexes with an access
// chain. The helper then reads and writes the caller's own storage. Apple also
// takes &x, a + 1 and a pointer reassigned in the body; none of those is an
// array the helper can name, so each is refused.
Emitter::HelperFunction& Emitter::pointerSpecialisation(const Expression& call, HelperFunction& generic,
	size_t first, std::vector<Id>& arrays) {
	const FunctionDecl& definition = *generic.definition;
	std::vector<uint32_t> lengths(definition.parameters.size(), 0);
	std::vector<Id> variables(definition.parameters.size(), InvalidId);
	std::vector<std::shared_ptr<Binding>> resourceStructs(definition.parameters.size());
	std::vector<Id> resourceLeaves;
	bool any = false;
	for (size_t i = 0; i < call.arguments.size(); ++i) {
		const Parameter& parameter = definition.parameters[first + i];
		if (const StructDecl* resources = resourceStructOf(parameter.type)) {
			const std::string what = "argument " + std::to_string(i + 1) + " of the call to \"" + definition.name
				+ "\"";
			if (parameter.isReference && parameter.type.addressSpace == AddressSpace::Constant) {
				throw CompileError(what + ": parameter \"" + parameter.name + "\" is a constant reference to a "
					"struct of texture and sampler pointers, which is not lowered; take it by thread reference");
			}
			const Binding* aggregate = resourceAggregate(*call.arguments[i]);
			if (!aggregate || aggregate->resourceStruct != resources) {
				throw CompileError(what + " has to name a " + resources->name + " (a local, a member of one, or "
					"a parameter of the calling function)");
			}
			resourceStructLeaves(*aggregate, "", resourceLeaves, what);
			resourceLeaves.push_back(InvalidId);
			auto snapshot = std::make_shared<Binding>(*aggregate);
			snapshot->resourceParameter = true;
			resourceStructs[first + i] = snapshot;
			any = true;
			continue;
		}
		if (!parameter.type.isPointer || parameter.type.resource != ResourceKind::None) {
			continue;
		}
		any = true;

		const std::string what = "argument " + std::to_string(i + 1) + " of the call to \""
			+ definition.name + "\"";
		const Expression& argument = *call.arguments[i];

		// A device or constant pointer takes a whole buffer: an entry point's
		// own buffer parameter, or the pointer parameter of the calling helper.
		if (parameter.type.addressSpace == AddressSpace::Device
			|| parameter.type.addressSpace == AddressSpace::Constant) {
			arrays[first + i] = bufferPointerArgument(argument, parameter, what);
			continue;
		}

		// A threadgroup pointer takes a threadgroup local array in the same way, in Workgroup storage.
		const bool threadgroup = parameter.type.addressSpace == AddressSpace::Threadgroup;
		const spirv::StorageClassValue storage = threadgroup
			? spirv::StorageClass::Workgroup : spirv::StorageClass::Function;
		const Binding* binding = findBinding(argument);
		if (!binding || !binding->isPointer || !binding->pointeeMsl.arrayLength
			|| binding->storageClass != storage || binding->isAddress) {
			throw CompileError(what + " has to name a " + (threadgroup ? "threadgroup " : "") + "local array "
				"(or a pointer parameter of the calling helper), since parameter \"" + parameter.name
				+ "\" is a " + (threadgroup ? "threadgroup " : "") + "pointer to its elements; &x, a + n and "
				"pointers into a buffer are not lowered yet");
		}
		// A kernel's [[threadgroup(n)]] argument is sized when the pipeline is made, so no helper
		// specialised on a length can take it.
		if (*binding->pointeeMsl.arrayLength == UINT32_MAX) {
			throw CompileError(what + " is a threadgroup argument of the kernel, whose length the pipeline "
				"sets, and a threadgroup pointer parameter takes only a threadgroup local array yet");
		}

		const PointerFit fit = pointerFit(*binding, parameter.type);
		const Type& element = fit.element;
		const Type& wanted = fit.wanted;
		const std::vector<uint32_t>& shape = fit.shape;
		const std::vector<uint32_t>& wantedShape = fit.wantedShape;
		if (!fit.matches) {
			const auto spelled = [&](const Type& base, const std::vector<uint32_t>& lengths) {
				std::string name = typeName(base);
				for (const uint32_t length: lengths) { name += "[" + std::to_string(length) + "]"; }
				return name;
			};
			throw CompileError(what + " is an array of " + spelled(element, shape) + ", and parameter \""
				+ parameter.name + "\" points at " + spelled(wanted, wantedShape));
		}
		if (binding->readOnly && !parameter.type.isConst) {
			throw CompileError(what + " is const, and parameter \"" + parameter.name
				+ "\" is a pointer that can change it");
		}

		lengths[first + i] = *binding->pointeeMsl.arrayLength;
		arrays[first + i] = binding->id;
		if (threadgroup) {
			variables[first + i] = binding->id;
		}
	}

	if (!any) {
		return generic;
	}

	std::vector<uint32_t> key = lengths;
	key.insert(key.end(), variables.begin(), variables.end());
	key.insert(key.end(), resourceLeaves.begin(), resourceLeaves.end());
	const auto slot = _pointerSpecialisations.emplace(std::make_pair(generic.definition, key), generic);
	if (slot.second) {
		slot.first->second.arrayLengths = lengths;
		slot.first->second.threadgroupVariables = variables;
		slot.first->second.resourceStructs = resourceStructs;
	}
	return slot.first->second;
}

// An element, a member, or a reference local bound to one is passed through a
// temporary copied back after the call, so a second reference argument naming
// the same storage would have its write overwritten by the stale copy. Two
// bare variables are the same pointer and alias as C++ does.
void Emitter::rejectAliasedReferenceArguments(const Expression& call, const FunctionDecl& definition,
	size_t first, const Expression* receiver) {
	struct Passed { const Expression* rootExpr; std::string root; bool temporary; std::vector<AccessStep> steps; };
	std::vector<Passed> passed;
	const auto consider = [&](const Expression& argument) {
		if (argument.kind != ExpressionKind::Identifier && argument.kind != ExpressionKind::Index
			&& argument.kind != ExpressionKind::Member) {
			return;
		}
		const Expression& root = storeRoot(argument);
		if (root.kind != ExpressionKind::Identifier || isComputedValue(argument)) {
			return;
		}
		const Binding* bound = findBinding(root);
		std::string rootName;
		std::vector<AccessStep> steps;
		accessChain(argument, rootName, steps);
		passed.push_back({ &root, root.name, argument.kind != ExpressionKind::Identifier
			|| (bound && bound->isAddress), std::move(steps) });
	};
	if (first && receiver && definition.parameters[0].isMutableReference()) {
		consider(*receiver);
	}
	for (size_t i = 0; i < call.arguments.size(); ++i) {
		if (definition.parameters[first + i].isMutableReference()) {
			consider(*call.arguments[i]);
		}
	}

	// A copied-in element or member is stale for anything else that reads or writes the same
	// storage during the call: a pointer parameter handed the whole array, or an argument that
	// writes (assignment, a call of a helper) while naming that storage.
	const bool copiedIn = std::any_of(passed.begin(), passed.end(), [](const Passed& p) { return p.temporary; });
	if (copiedIn) {
		const auto mayWrite = [&](const auto& self, const Expression& e) -> bool {
			if (e.kind == ExpressionKind::Assign) {
				return true;
			}
			// A helper writes the caller's storage only through a reference or a pointer parameter.
			if (e.kind == ExpressionKind::Call && e.left->kind == ExpressionKind::Identifier) {
				const auto takesAddress = [](const HelperFunction& helper) {
					return std::any_of(helper.definition->parameters.begin(), helper.definition->parameters.end(),
						[](const Parameter& p) { return p.isMutableReference() || p.type.isPointer; });
				};
				const auto overloads = _overloads.find(e.left->name);
				const auto single = _helpers.find(e.left->name);
				if (overloads != _overloads.end()
					? std::any_of(overloads->second.begin(), overloads->second.end(),
						[&](const HelperFunction* h) { return takesAddress(*h); })
					: single != _helpers.end() && takesAddress(single->second)) {
					return true;
				}
			}
			for (const Expression* child: { e.left.get(), e.right.get() }) {
				if (child && self(self, *child)) return true;
			}
			return std::any_of(e.arguments.begin(), e.arguments.end(),
				[&](const ExpressionPtr& a) { return self(self, *a); });
		};
		std::set<std::string> roots;
		for (const Passed& p: passed) {
			if (p.temporary) roots.insert(p.root);
		}
		for (size_t i = 0; i < call.arguments.size(); ++i) {
			const Parameter& parameter = definition.parameters[first + i];
			if (parameter.isMutableReference()) {
				continue;
			}
			std::set<std::string> names;
			collectIdentifiers(*call.arguments[i], names, false);
			const bool sharesRoot = std::any_of(names.begin(), names.end(),
				[&](const std::string& n) { return roots.count(n) > 0; });
			if ((parameter.type.isPointer && sharesRoot) || mayWrite(mayWrite, *call.arguments[i])) {
				throw CompileError("the call to \"" + definition.name + "\" passes an element or member through "
					"a reference parameter, and another argument reads or writes the same storage "
					"(a pointer to it, or an expression with side effects); the reference is a copy "
					"that is written back after the call, so that is not lowered yet");
			}
		}
	}

	// Two places of one variable that no run can make the same (different members, or different
	// literal indices at the first step they differ) are separate copies in and out, so the callee
	// cannot tell them from two variables. One that is a prefix of the other, or a dynamic index,
	// may overlap and stays refused.
	const auto disjoint = [](const std::vector<AccessStep>& a, const std::vector<AccessStep>& b) {
		for (size_t k = 0; k < a.size() && k < b.size(); ++k) {
			if (a[k].isDereference || a[k].isArrow || b[k].isDereference || b[k].isArrow
				|| a[k].isIndex != b[k].isIndex) {
				return false;
			}
			if (!a[k].isIndex) {
				if (a[k].memberName != b[k].memberName) {
					return true;
				}
				continue;
			}
			const bool literals = a[k].index->kind == ExpressionKind::IntLiteral
				&& b[k].index->kind == ExpressionKind::IntLiteral;
			if (!literals) {
				return false;
			}
			if (a[k].index->intValue != b[k].index->intValue) {
				return true;
			}
		}
		return false;
	};

	for (size_t i = 0; i < passed.size(); ++i) {
		for (size_t j = i + 1; j < passed.size(); ++j) {
			const bool sameRoot = passed[i].root == passed[j].root
				&& passed[i].rootExpr->fileScope == passed[j].rootExpr->fileScope;
			const Binding* bi = findBinding(*passed[i].rootExpr);
			const Binding* bj = findBinding(*passed[j].rootExpr);
			const bool viaAddress = (passed[i].temporary || passed[j].temporary)
				&& ((bi && bi->isAddress) || (bj && bj->isAddress));
			const bool apart = sameRoot && !viaAddress && disjoint(passed[i].steps, passed[j].steps);
			if (!apart && ((sameRoot && (passed[i].temporary || passed[j].temporary)) || viaAddress)) {
				throw CompileError("the call to \"" + definition.name + "\" passes the same variable "
					"through two reference parameters, one of them as a member or element, and the two "
					"places may overlap (one holds the other, or an index is not a literal); that is "
					"not lowered yet");
			}
		}
	}
}

} // namespace mslc

namespace mslc {

// A device or constant pointer local. It is a Function variable holding a
// PhysicalStorageBuffer pointer to one element, the way a helper's pointer
// parameter is, so it can be assigned, stepped and compared; each use loads it.
void Emitter::declarePointerLocal(const VariableDeclaration& declaration, const Type& type) {
	if (type.arrayLength || !type.innerArrayLengths.empty()) {
		throw CompileError("an array of pointers (\"" + declaration.name + "\") is not lowered yet");
	}
	if (type.scalar == ScalarKind::Bool && type.namedType.empty()) {
		throw CompileError("a bool pointer local (\"" + declaration.name + "\") is not lowered yet");
	}
	const Id pointee = bufferParamTypes(type).first;
	const Id variable = _builder.emitDeclTyped(spirv::OpVariable,
		_types.pointer(spirv::StorageClass::Function,
			_types.pointer(spirv::StorageClass::PhysicalStorageBuffer, pointee)),
		{ static_cast<uint32_t>(spirv::StorageClass::Function) });

	Binding bound;
	bound.id = variable;
	bound.isPointer = true;
	bound.pointeeType = pointee;
	bound.storageClass = spirv::StorageClass::PhysicalStorageBuffer;
	bound.structType = type.namedType.empty() ? nullptr : _unit.findStruct(type.namedType);
	bound.elementPointer = true;
	bound.pointerVariable = true;
	bound.pointerConst = type.isPointerConst;
	bound.readOnly = type.isConst || type.addressSpace == AddressSpace::Constant;
	bound.pointeeMsl = type;
	bound.pointeeMsl.isPointer = false;
	bound.pointeeMsl.isConst = false;

	Id initial = InvalidId;
	if (declaration.initializer) {
		Parameter parameter;
		parameter.type = type;
		parameter.name = declaration.name;
		initial = bufferPointerArgument(*declaration.initializer, parameter,
			"the initialiser of the pointer \"" + declaration.name + "\"");
	}
	_bindings[declaration.name] = bound;
	if (initial != InvalidId) {
		_builder.emit(spirv::OpStore, { variable, initial });
	}
}

// p = q, p += n and p -= n on a pointer local; p++ and ++p as a statement come
// here as p += 1.
bool Emitter::assignPointerLocal(const Expression& left, const Expression& right,
	std::optional<BinaryOperator> compound) {
	if (left.kind != ExpressionKind::Identifier || left.fileScope) {
		return false;
	}
	const Binding* found = findBinding(left);
	if (!found || !found->pointerVariable) {
		return false;
	}
	const Binding binding = *found;
	if (binding.pointerConst) {
		throw CompileError("cannot assign to the pointer \"" + left.name + "\", which is const");
	}
	Id value = InvalidId;
	if (!compound) {
		Parameter parameter;
		parameter.type = binding.pointeeMsl;
		parameter.type.isPointer = true;
		parameter.type.isConst = binding.pointeeMsl.isConst || binding.readOnly;
		parameter.name = left.name;
		value = bufferPointerArgument(right, parameter, "the value assigned to the pointer \"" + left.name + "\"");
	} else if (*compound == BinaryOperator::Add || *compound == BinaryOperator::Subtract) {
		value = pointerStep(binding, InvalidId, &right, *compound == BinaryOperator::Subtract);
	} else {
		throw CompileError("only = += and -= apply to the pointer \"" + left.name + "\"");
	}
	_builder.emit(spirv::OpStore, { binding.id, value });
	return true;
}

// p == q, p != q, p < q and so on between two pointers into buffers: the
// addresses compared as 64-bit integers.
std::optional<Id> Emitter::emitPointerComparison(const Expression& expression) {
	uint16_t opcode = 0;
	switch (expression.binaryOperator) {
		case BinaryOperator::Equal: opcode = spirv::OpIEqual; break;
		case BinaryOperator::NotEqual: opcode = spirv::OpINotEqual; break;
		case BinaryOperator::Less: opcode = spirv::OpULessThan; break;
		case BinaryOperator::LessEqual: opcode = spirv::OpULessThanEqual; break;
		case BinaryOperator::Greater: opcode = spirv::OpUGreaterThan; break;
		case BinaryOperator::GreaterEqual: opcode = spirv::OpUGreaterThanEqual; break;
		default: return std::nullopt;
	}
	if (!pointerForm(*expression.left) || !pointerForm(*expression.right)) {
		return std::nullopt;
	}
	const Binding* root = pointerRoot(*expression.left);
	Parameter parameter;
	parameter.type = root->pointeeMsl;
	parameter.type.isPointer = true;
	parameter.type.isConst = true;
	const Id u64 = _types.scalar(ScalarKind::ULong);
	Id sides[2];
	const Expression* operands[2] = { expression.left.get(), expression.right.get() };
	for (int i = 0; i < 2; ++i) {
		sides[i] = _builder.emitTyped(spirv::OpConvertPtrToU, u64,
			{ bufferPointerArgument(*operands[i], parameter, "an operand of a pointer comparison") });
	}
	return _builder.emitTyped(opcode, _boolType, { sides[0], sides[1] });
}

// A pointer-valued expression that is not a name, such as p - 1 or p++, bound as a helper's pointer
// parameter is: the value is the element it points at, so the access chain built on it indexes or
// reaches into that element.
Binding Emitter::pointerTempBinding(const Expression& expression) {
	const Binding* root = pointerRoot(expression);
	Parameter parameter;
	parameter.type = root->pointeeMsl;
	parameter.type.isPointer = true;
	parameter.type.isConst = true;
	parameter.name = "pointer";
	const Id value = bufferPointerArgument(expression, parameter, "a pointer expression");
	Binding bound;
	bound.id = value;
	bound.isPointer = true;
	bound.pointeeType = root->pointeeType;
	bound.storageClass = spirv::StorageClass::PhysicalStorageBuffer;
	bound.structType = root->structType;
	bound.elementPointer = true;
	bound.readOnly = root->readOnly;
	bound.pointeeMsl = root->pointeeMsl;
	return bound;
}

// The name a pointer expression is bound to for the statement being emitted, or none when the expression
// is not a pointer form.
const Expression* Emitter::pointerTailRoot(const Expression& tail) {
	if (!pointerForm(tail)) {
		return nullptr;
	}
	const auto known = _pointerTempOf.find(&tail);
	if (known != _pointerTempOf.end()) {
		return known->second;
	}
	Binding bound = pointerTempBinding(tail);
	_pointerTemps.emplace_back();
	Expression& name = _pointerTemps.back();
	name.kind = ExpressionKind::Identifier;
	name.name = "<pointer " + std::to_string(_pointerTemps.size()) + ">";
	name.line = tail.line;
	_bindings[name.name] = std::move(bound);
	_pointerTempOf[&tail] = &name;
	return &name;
}

} // namespace mslc
