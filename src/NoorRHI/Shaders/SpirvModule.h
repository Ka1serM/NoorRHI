#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <spirv/unified1/spirv.hpp11>

#include "NoorRHI/Core/Error.h"

namespace NoorRHI {

class SpirvModule {
public:
    [[nodiscard]] std::expected<void, Error> read(std::span<const std::uint32_t> words);
    [[nodiscard]] std::expected<void, Error> lowerForWebGpu();
    std::vector<std::uint32_t> write() const;

    bool hasCapability(spv::Capability capability) const;
    bool hasStorageImages();
    bool hasFunction(std::string_view name) { return function(name) != 0; }
    //! A variable at binding moves to target, and when target already has a variable of the same type, the two become one.
    [[nodiscard]] std::expected<void, Error> moveBinding(std::uint32_t set, std::uint32_t binding, std::uint32_t target);
    //! The named function takes the donor body, donor types merge by structure, and donor callees link to host functions of the same name and type.
    [[nodiscard]] std::expected<void, Error> replaceFunction(std::string_view name, std::span<const std::uint32_t> donor);
    //! The code with its named function replaced as replaceFunction does; it reads only the instructions before the functions and copies the rest.
    [[nodiscard]] static std::expected<std::vector<std::uint32_t>, Error> spliceFunction(std::span<const std::uint32_t> code, std::string_view name,
                                                                                         std::span<const std::uint32_t> donor);
    struct AddedFunction {
        std::string_view name;
        std::span<const std::uint32_t> donor;
        std::string_view donorName;
    };
    //! Copies each donor function donorName and its callees as the function name, in order; callees and variables link to the host as in replaceFunction.
    [[nodiscard]] std::expected<void, Error> addFunctions(std::span<const AddedFunction> functions);
    //! The function name(index, payload) calls callee index with the payload and returns its result, or returns the payload for other indices.
    [[nodiscard]] std::expected<void, Error> writeSwitch(std::string_view name, std::span<const std::string_view> callees);

private:
    //! The operands of an instruction; most fit in place, so that reading a module of many instructions allocates little.
    class Operands {
    public:
        Operands() = default;
        Operands(std::initializer_list<std::uint32_t> values) : Operands(values.begin(), values.end()) {}
        Operands(const std::vector<std::uint32_t>& values) : Operands(values.begin(), values.end()) {}
        template <std::input_iterator Iterator>
        Operands(Iterator first, const Iterator last) {
            for (; first != last; ++first)
                push_back(*first);
        }
        std::size_t size() const { return count; }
        bool empty() const { return count == 0; }
        std::uint32_t* data() { return count > local.size() ? heap.data() : local.data(); }
        const std::uint32_t* data() const { return count > local.size() ? heap.data() : local.data(); }
        std::uint32_t* begin() { return data(); }
        std::uint32_t* end() { return data() + count; }
        const std::uint32_t* begin() const { return data(); }
        const std::uint32_t* end() const { return data() + count; }
        std::uint32_t& operator[](const std::size_t index) { return data()[index]; }
        const std::uint32_t& operator[](const std::size_t index) const { return data()[index]; }
        std::uint32_t& back() { return data()[count - 1]; }
        const std::uint32_t& back() const { return data()[count - 1]; }
        void push_back(const std::uint32_t value) {
            if (count < local.size()) {
                local[count++] = value;
                return;
            }
            if (count == local.size())
                heap.assign(local.begin(), local.end());
            heap.push_back(value);
            ++count;
        }
        void insert(const std::uint32_t* position, const std::uint32_t value) { insert(position, &value, &value + 1); }
        template <std::input_iterator Iterator>
        void insert(const std::uint32_t* position, const Iterator first, const Iterator last) {
            std::vector<std::uint32_t> values(begin(), end());
            values.insert(values.begin() + (position - begin()), first, last);
            *this = Operands(values);
        }
        template <class Predicate>
        void eraseIf(Predicate predicate) {
            std::vector<std::uint32_t> values(begin(), end());
            std::erase_if(values, predicate);
            *this = Operands(values);
        }
        bool operator==(const Operands& other) const { return std::ranges::equal(*this, other); }

    private:
        std::array<std::uint32_t, 6> local{};
        std::vector<std::uint32_t> heap;
        std::size_t count = 0;
    };
    struct Instruction {
        spv::Op op;
        Operands operands;
    };
    using Rewriter = std::function<bool(const Instruction&, std::vector<Instruction>&)>;
    struct Block {
        std::uint32_t label = 0;
        std::size_t begin = 0;
        std::size_t end = 0;
    };
    struct Annotations {
        std::unordered_map<std::uint32_t, std::vector<Instruction>> decorations;
        std::unordered_map<std::uint32_t, std::string> names;

        const std::vector<Instruction>& of(std::uint32_t id) const;
        std::string_view name(std::uint32_t id) const;
    };
    struct Merge {
        SpirvModule& donor;
        std::map<std::uint32_t, std::uint32_t> ids;
        std::set<std::uint32_t> active;
        std::vector<std::uint32_t> copies;
        std::vector<Instruction> annotations;
        //! The type of each host function, taken before the functions are set apart.
        std::map<std::uint32_t, std::uint32_t> functionTypes;
        //! The annotations and names of the host, kept current as the merge adds to it.
        Annotations hostAnnotations;
        //! The donor instruction that defines each id, as the donor does not change while it merges.
        std::vector<const Instruction*> definitions = donor.definitionTable();
        Annotations donorAnnotations = donor.annotationIndex();

        const Instruction* definition(const std::uint32_t id) const { return id < definitions.size() ? definitions[id] : nullptr; }
    };
    //! The merged body of a replaced function and the donor callees copied for it.
    struct Replacement {
        std::vector<Instruction> body;
        std::vector<Instruction> copies;
    };
    struct SwitchBreak {
        std::uint32_t header = 0;
        std::uint32_t merge = 0;
        std::uint32_t loopMerge = 0;
        std::uint32_t loopContinue = 0;
        std::vector<std::uint32_t> breaks;
    };

    void lowerDrawParameters();
    void lowerHalfConversions();
    [[nodiscard]] std::expected<void, Error> lowerSwitchBreaks();
    [[nodiscard]] std::expected<void, Error> lowerSwitchBreak(const SwitchBreak& found);
    std::optional<SwitchBreak> findSwitchBreak();
    std::vector<Block> blocks() const;
    std::vector<std::uint32_t> successors(const Instruction& terminator);
    void sortBlocks();
    [[nodiscard]] std::expected<void, Error> lowerPackedComponents();
    [[nodiscard]] std::expected<void, Error> mergeComponents(spv::StorageClass storage, std::uint32_t location, const std::vector<std::uint32_t>& members);
    [[nodiscard]] std::expected<void, Error> lowerTexelBuffers();
    [[nodiscard]] std::expected<void, Error> mergeAliasedBuffers();
    [[nodiscard]] std::expected<void, Error> checkBindings() const;
    [[nodiscard]] std::expected<void, Error> checkFiniteConstants();

    [[nodiscard]] std::expected<std::uint32_t, Error> mergeId(Merge& merge, std::uint32_t id);
    [[nodiscard]] std::expected<std::uint32_t, Error> mergeGlobal(Merge& merge, std::uint32_t id);
    [[nodiscard]] std::expected<std::uint32_t, Error> mergeVariable(Merge& merge, std::uint32_t id);
    [[nodiscard]] std::expected<std::vector<Instruction>, Error> mergeDecorations(Merge& merge, std::uint32_t id);
    [[nodiscard]] std::expected<std::uint32_t, Error> mergeFunction(Merge& merge, std::uint32_t id);
    [[nodiscard]] std::expected<std::vector<Instruction>, Error> mergeBody(Merge& merge, std::uint32_t function, bool replacing,
                                                                       std::span<const std::uint32_t> parameters);
    void mergeCapabilities(const SpirvModule& donor);
    //! Merges the donor function of that name as the body of host, which has hostType and parameters; donor annotations go to this module.
    [[nodiscard]] std::expected<Replacement, Error> mergeReplacement(Merge& merge, std::string_view functionName, std::uint32_t host, std::uint32_t hostType,
                                                                     std::span<const std::uint32_t> parameters);
    static std::size_t instructionWords(std::span<const Instruction> items);
    static void appendWords(std::vector<std::uint32_t>& words, std::span<const Instruction> items);
    std::vector<std::size_t> idPositions(const Instruction& instruction);
    //! The instructions before the first function: the layout of SPIR-V keeps every name and annotation there.
    std::span<const Instruction> globals() const;
    std::vector<Instruction> decorations(std::uint32_t id) const;
    std::string_view name(std::uint32_t id) const;
    std::uint32_t function(std::string_view name, std::uint32_t type = 0);
    std::uint32_t function(std::string_view name, std::uint32_t type, const std::map<std::uint32_t, std::uint32_t>& types) const;
    std::map<std::uint32_t, std::uint32_t> functionTypes() const;
    std::pair<std::size_t, std::size_t> functionRange(std::uint32_t id) const;

    static std::uint32_t resultId(const Instruction& instruction);
    Instruction* definition(std::uint32_t id);
    std::vector<const Instruction*> definitionTable() const;
    Annotations annotationIndex() const;
    std::uint32_t decoration(std::uint32_t id, spv::Decoration kind) const;
    bool decorated(std::uint32_t id, spv::Decoration kind) const;
    std::vector<std::uint32_t> variables() const;
    std::uint32_t pointee(std::uint32_t variable);
    spv::StorageClass storageClass(std::uint32_t variable);

    std::uint32_t newId() { return bound++; }
    std::uint32_t type(spv::Op op, std::vector<std::uint32_t> operands);
    std::uint32_t newType(spv::Op op, std::vector<std::uint32_t> operands);
    std::uint32_t constant(std::uint32_t type, std::uint32_t value);
    std::uint32_t boolConstant(bool value);
    std::uint32_t extInstImport(std::string_view name);
    std::uint32_t variableAt(std::uint32_t set, std::uint32_t binding) const;
    std::size_t terminatorPosition(const Block& block) const;
    bool referenced(std::uint32_t id) const;
    void addAnnotation(Instruction instruction);
    void addGlobal(Instruction instruction);
    void removeVariable(std::uint32_t id);
    void removeDefinition(std::uint32_t id);
    void removeCapability(spv::Capability capability);
    void rewriteFunctions(const Rewriter& rewriter);

    std::uint32_t version = 0;
    std::uint32_t generator = 0;
    std::uint32_t bound = 0;
    std::vector<Instruction> instructions;
};

}
