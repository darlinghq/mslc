#include "sema/emitter.h"

#include "layout.h"

namespace mslc {

// An argument buffer is a struct with a texture or sampler member or one carrying [[id]] (the MSL
// specification, 2.13). A struct of thread pointers to textures and samplers is not one: it is a set of
// names (resource_structs.cpp).
static bool isArgumentBufferStruct(const StructDecl& decl) {
	for (const StructField& field: decl.fields) {
		if ((field.type.resource != ResourceKind::None && !field.type.isPointer) || field.attributes.id) {
			return true;
		}
	}
	return false;
}

void requireNoResourceMembers(const StructDecl& decl) {
	for (const StructField& field: decl.fields) {
		if (field.type.resource != ResourceKind::None && !field.type.isPointer) {
			throw CompileError("the member \"" + field.name + "\" of \"" + decl.name + "\" is a "
				+ typeName(field.type) + ", which has no memory layout; a struct of textures and samplers is "
				"lowered only as an argument buffer parameter (constant or device S& s)");
		}
	}
}

const StructDecl* Emitter::argumentBufferStructOf(const Type& type) const {
	if (type.namedType.empty()) {
		return nullptr;
	}
	const StructDecl* decl = _unit.findStruct(type.namedType);
	return decl && isArgumentBufferStruct(*decl) ? decl : nullptr;
}

// A parameter that is an argument buffer: flattened, so that each member is a binding of its own and the
// shader never reads the buffer's memory. Textures and samplers are declared with the other resources
// (declareArgumentBufferResources); a pointer member is a member of the binding-0 address block, as a pointer
// parameter of the same name would be.
void Emitter::declareArgumentBuffer(const Parameter& parameter, size_t index, uint32_t metalIndex) {
	const StructDecl& decl = *argumentBufferStructOf(parameter.type);
	const std::string what = "argument buffer \"" + parameter.name + "\" (" + decl.name + ")";
	if (parameter.type.isPointer) {
		throw CompileError(what + " is passed as a pointer, which indexes an array of argument buffers; mslc "
			"lowers one argument buffer taken by reference (constant " + decl.name + "& or device "
			+ decl.name + "&)");
	}
	if (!parameter.isReference) {
		throw CompileError(what + " is taken by value; an argument buffer is taken by reference in the constant "
			"or device address space");
	}
	if (parameter.type.addressSpace != AddressSpace::Constant && parameter.type.addressSpace != AddressSpace::Device) {
		throw CompileError(what + " has to be in the constant or device address space");
	}
	const ParameterAttributes& attributes = parameter.attributes;
	if (attributes.stageIn || attributes.builtin || attributes.colorIndex || attributes.textureIndex
		|| attributes.samplerIndex || attributes.threadgroupIndex) {
		throw CompileError(what + " takes [[buffer(n)]] only");
	}

	ArgumentBuffer buffer;
	buffer.parameter = &parameter;
	buffer.index = index;
	buffer.metalIndex = metalIndex;
	int64_t previousMax = -1;
	for (const StructField& field: decl.fields) {
		const Type& type = field.type;
		const std::string member = "the member \"" + field.name + "\" of " + what;
		if (type.resource != ResourceKind::None) {
			if (type.isPointer) {
				throw CompileError(member + " is a pointer to a " + typeName(type) + ", which an argument buffer "
					"does not hold; declare the texture or sampler itself");
			}
			if (!type.isTexture() && type.resource != ResourceKind::Sampler) {
				throw CompileError(member + " is a " + typeName(type) + ", which mslc does not lower in an "
					"argument buffer; it takes textures, samplers and pointers");
			}
		} else if (type.isPointer) {
			if (type.addressSpace != AddressSpace::Device && type.addressSpace != AddressSpace::Constant) {
				throw CompileError(member + " is a pointer that is not in the device or constant address space");
			}
			if (const StructDecl* pointee = argumentBufferStructOf(type); pointee && !type.namedType.empty()) {
				throw CompileError(member + " is a pointer to an argument buffer (" + pointee->name
					+ "), which is not lowered");
			}
		} else if (!type.namedType.empty() && argumentBufferStructOf(type)) {
			throw CompileError(member + " is an argument buffer nested in an argument buffer, which is not lowered");
		} else {
			throw CompileError(member + " is a " + typeName(type) + ", a data member. Flattening gives it no "
				"binding, so mslc lowers textures, samplers and pointers in an argument buffer");
		}
		if (type.arrayLength && (type.resource == ResourceKind::None || !type.isStdArray || !type.innerArrayLengths.empty())) {
			throw CompileError(member + " is " + (type.resource == ResourceKind::None
				? "an array of pointers, which is not lowered; a pointer member is one buffer"
				: "a C array of textures or samplers; write array<T, N>") + "");
		}

		ArgumentMember entry;
		entry.field = &field;
		entry.length = type.arrayLength.value_or(1);
		entry.isArray = type.arrayLength.has_value();
		const int64_t id = field.attributes.id ? static_cast<int64_t>(*field.attributes.id) : previousMax + 1;
		if (id <= previousMax) {
			throw CompileError(member + " has id " + std::to_string(id) + ", which does not follow the id "
				+ std::to_string(previousMax) + " before it; the ids of an argument buffer increase and none repeats");
		}
		entry.id = static_cast<uint32_t>(id);
		previousMax = id + static_cast<int64_t>(entry.length) - 1;

		if (type.resource == ResourceKind::None) {
			Parameter pointer;
			pointer.type = type;
			pointer.name = parameter.name + "." + field.name;
			declareBufferParameter(pointer, index, metalIndex, false);
			entry.blockMember = _bindings[pointer.name].memberIndex;
		}
		buffer.members.push_back(entry);
	}
	_argumentBuffers.push_back(std::move(buffer));
}

// Each texture and sampler member at the next binding, then the argument buffer's reflection entry.
void Emitter::declareArgumentBufferResources() {
	for (ArgumentBuffer& buffer: _argumentBuffers) {
		std::string members;
		// Metal's argument encoder packs the members in declaration order, 8 bytes per element (a texture,
		// a sampler or a pointer is 8 bytes aligned to 8), arrays contiguous; the ids say which slot, not where.
		uint64_t offset = 0;
		for (ArgumentMember& member: buffer.members) {
			offset = alignTo(offset, std::max<uint32_t>(8, member.field->alignment));
			const uint64_t size = uint64_t(8) * member.length;
			if (offset + size > UINT32_MAX) {
				throw CompileError("an argument buffer is larger than 4 GiB, which a buffer offset cannot hold");
			}
			const std::string layout = ", \"offset\": " + std::to_string(offset)
				+ ", \"size\": " + std::to_string(size);
			offset += size;
			const Type& type = member.field->type;
			const std::string name = buffer.parameter->name + "." + member.field->name;
			std::string json;
			if (type.resource == ResourceKind::None) {
				const bool readOnly = type.isConst || type.addressSpace == AddressSpace::Constant;
				json = "{ \"name\": \"" + member.field->name + "\", \"kind\": \"Pointer\", \"id\": "
					+ std::to_string(member.id) + ", \"array_length\": " + std::to_string(member.length) + layout
					+ ", \"descriptor\": " + descriptorJson(0) + ", \"descriptor_type\": \"Address\""
					+ ", \"member\": " + std::to_string(member.blockMember)
					+ ", \"access\": \"" + (readOnly ? "Read" : "ReadWrite") + "\" }";
			} else if (type.resource == ResourceKind::Sampler) {
				member.binding = _nextBinding++;
				declareSamplerVariable(type, name, member.binding, member.isArray ? member.length : 0);
				json = "{ \"name\": \"" + member.field->name + "\", \"kind\": \"Sampler\", \"id\": "
					+ std::to_string(member.id) + ", \"array_length\": " + std::to_string(member.length) + layout
					+ ", \"descriptor\": " + descriptorJson(member.binding) + ", \"descriptor_type\": \"Sampler\" }";
			} else {
				member.binding = _nextBinding++;
				declareTextureVariable(type, name, member.binding, member.isArray ? member.length : 0);
				const bool texelBuffer = type.resource == ResourceKind::TextureBuffer;
				json = "{ \"name\": \"" + member.field->name + "\", \"kind\": \"Texture\", \"id\": "
					+ std::to_string(member.id) + ", \"array_length\": " + std::to_string(member.length) + layout
					+ ", \"descriptor\": " + descriptorJson(member.binding) + ", \"descriptor_type\": \""
					+ (texelBuffer ? (type.isStorageTexture() ? "StorageTexelBuffer" : "UniformTexelBuffer")
						: type.isStorageTexture() ? "StorageImage" : "SampledImage") + "\""
					+ ", \"texture_access\": \""
					+ (type.textureAccess == TextureAccess::Write ? "Write"
						: type.textureAccess == TextureAccess::Read ? "Read"
						: type.textureAccess == TextureAccess::ReadWrite ? "ReadWrite" : "Sample") + "\" }";
			}
			members += (members.empty() ? "" : ", ") + json;
		}
		addReflectionEntry("{ \"kind\": \"ArgumentBuffer\", \"metal_index\": " + std::to_string(buffer.metalIndex)
			+ ", \"param_index\": " + std::to_string(buffer.index)
			+ ", \"name\": \"" + buffer.parameter->name + "\", \"address_space\": \""
			+ addressSpaceName(buffer.parameter->type.addressSpace) + "\", \"encoded_length\": "
			+ std::to_string(offset) + ", \"alignment\": 8, \"members\": [ " + members + " ] }");
	}
}

// A helper is emitted once per module, whichever entry point reaches it first, so whether its resource
// parameters may be non-uniform is a property of the module: any argument buffer struct with a descriptor array.
bool Emitter::hasResourceArrays() const {
	return std::any_of(_unit.structs.begin(), _unit.structs.end(), [](const StructDecl& decl) {
		return std::any_of(decl.fields.begin(), decl.fields.end(), [](const StructField& field) {
			return field.type.resource != ResourceKind::None && field.type.arrayLength;
		});
	});
}

namespace {

struct Rewriter {
	const std::map<std::string, const StructDecl*>& buffers;

	[[noreturn]] void asValue(const std::string& name) const {
		throw CompileError("the argument buffer \"" + name + "\" is used as a value; mslc flattens it to "
			"one binding per member, so only its members (" + name + ".member) can be named");
	}

	void declaration(const std::optional<VariableDeclaration>& declared, ExpressionPtr VariableDeclaration::* slot) const {
		if (!declared) {
			return;
		}
		if (buffers.count(declared->name)) {
			throw CompileError("\"" + declared->name + "\" is declared here and is also an argument buffer "
				"parameter; mslc resolves its members by name, so it cannot be shadowed");
		}
		auto& mutableDeclared = const_cast<VariableDeclaration&>(*declared);
		expression(mutableDeclared.*slot);
	}

	void expression(ExpressionPtr& node) const {
		if (!node) {
			return;
		}
		if (node->kind == ExpressionKind::Member && node->left && node->left->kind == ExpressionKind::Identifier
			&& !node->left->fileScope) {
			const auto found = buffers.find(node->left->name);
			if (found != buffers.end()) {
				const std::string& base = node->left->name;
				if (node->isArrow) {
					throw CompileError("\"" + base + "\" is a reference to an argument buffer; its members are "
						"reached with \".\"");
				}
				const bool known = std::any_of(found->second->fields.begin(), found->second->fields.end(),
					[&](const StructField& field) { return field.name == node->memberName; });
				if (!known) {
					throw CompileError("the argument buffer \"" + base + "\" (" + found->second->name
						+ ") has no member \"" + node->memberName + "\"");
				}
				auto named = std::make_unique<Expression>();
				named->kind = ExpressionKind::Identifier;
				named->name = base + "." + node->memberName;
				named->line = node->line;
				node = std::move(named);
				return;
			}
		}
		if (node->kind == ExpressionKind::Identifier && !node->fileScope && buffers.count(node->name)) {
			asValue(node->name);
		}
		expression(node->left);
		expression(node->right);
		for (ExpressionPtr& argument: node->arguments) {
			expression(argument);
		}
		for (InitializerElement& element: node->elements) {
			expression(element.value);
		}
	}

	void statement(Statement& node) const {
		expression(node.expression);
		expression(node.forCondition);
		expression(node.forIncrement);
		expression(node.whileCondition);
		declaration(node.declaration, &VariableDeclaration::initializer);
		declaration(node.forInitializer, &VariableDeclaration::initializer);
		for (StatementPtr& child: node.children) {
			statement(*child);
		}
		for (StatementPtr* nested: { &node.thenBranch, &node.elseBranch, &node.forBody, &node.whileBody }) {
			if (*nested) {
				statement(**nested);
			}
		}
		for (SwitchCase& kase: node.switchCases) {
			expression(kase.value);
			for (StatementPtr& child: kase.body) {
				statement(*child);
			}
		}
		for (StatementPtr& child: node.switchPreamble) {
			statement(*child);
		}
	}
};

}

// Names every use of "buffer.member" as the flattened binding "buffer.member", so the body reaches a texture,
// a sampler or a pointer member as it would a parameter of that name. The body belongs to this entry point
// alone (an argument buffer is not passed to a helper), and the rewrite is the same each time the entry point
// is emitted. A use of the buffer that is not a member access is refused.
void Emitter::rewriteArgumentBufferUses() {
	if (_argumentBuffers.empty()) {
		return;
	}
	std::map<std::string, const StructDecl*> buffers;
	for (const ArgumentBuffer& buffer: _argumentBuffers) {
		buffers[buffer.parameter->name] = argumentBufferStructOf(buffer.parameter->type);
	}
	Statement& body = const_cast<Statement&>(*_entryPoint->body);
	Rewriter{ buffers }.statement(body);
}

}
