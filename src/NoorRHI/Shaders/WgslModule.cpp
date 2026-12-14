#include "NoorRHI/Shaders/WgslModule.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <optional>
#include <set>
#include <span>

namespace NoorRHI {

namespace {

bool isIdentifierStart(const char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool isIdentifierPart(const char c) {
    return isIdentifierStart(c) || (c >= '0' && c <= '9');
}

std::string_view identifierAt(const std::string_view source, const std::size_t position) {
    std::size_t end = position;
    while (end < source.size() && isIdentifierPart(source[end]))
        ++end;
    return source.substr(position, end - position);
}

std::string_view baseName(const std::string_view name) {
    const std::size_t separator = name.rfind('_');
    if (separator == std::string_view::npos || separator + 1 == name.size())
        return name;
    for (std::size_t index = separator + 1; index < name.size(); ++index)
        if (name[index] < '0' || name[index] > '9')
            return name;
    return name.substr(0, separator);
}

std::size_t findBlockEnd(const std::string_view source, const std::size_t from) {
    std::size_t depth = 0;
    for (std::size_t index = source.find('{', from); index < source.size(); ++index)
        if (source[index] == '{')
            ++depth;
        else if (source[index] == '}' && --depth == 0)
            return index + 1;
    return std::string_view::npos;
}

std::size_t findAtLineStart(const std::string_view source, const std::string_view pattern) {
    for (std::size_t position = source.find(pattern); position != std::string_view::npos; position = source.find(pattern, position + 1))
        if (position == 0 || source[position - 1] == '\n')
            return position;
    return std::string_view::npos;
}

template <class Lookup>
std::string renameIdentifiers(const std::string_view source, const Lookup& lookup) {
    std::string result;
    result.reserve(source.size());
    for (std::size_t index = 0; index < source.size();) {
        if (isIdentifierStart(source[index])) {
            const std::string_view word = identifierAt(source, index);
            result += lookup(word);
            index += word.size();
            continue;
        }
        const bool number = source[index] >= '0' && source[index] <= '9';
        const std::size_t end = number ? index + identifierAt(source, index).size() : index + 1;
        result.append(source.substr(index, end - index));
        index = end;
    }
    return result;
}

enum class ItemKind : std::uint8_t { Function, Struct, Binding, Variable, Constant, Override };

//! A global declaration; key is the binding attributes of a binding, the address space of a variable and the id of an override.
struct Item {
    ItemKind kind = ItemKind::Function;
    std::string_view name;
    std::string_view text;
    std::string_view key;
};

std::size_t skipSpaces(const std::string_view source, std::size_t position) {
    while (position < source.size() && source[position] == ' ')
        ++position;
    return position;
}

std::vector<Item> parseItems(const std::string_view source) {
    std::vector<Item> items;
    for (std::size_t line = 0; line < source.size();) {
        const std::string_view rest = source.substr(line);
        std::size_t end = std::min(source.find('\n', line), source.size());
        Item item;
        if (rest.starts_with("fn ") || rest.starts_with("struct ")) {
            const bool function = rest.starts_with("fn ");
            item.kind = function ? ItemKind::Function : ItemKind::Struct;
            item.name = identifierAt(source, line + (function ? 3 : 7));
            const std::size_t block = findBlockEnd(source, line);
            if (block == std::string_view::npos)
                break;
            end = std::min(source.find('\n', block), source.size());
        } else if (rest.starts_with("@binding(") && rest.find(" var") < end - line) {
            item.kind = ItemKind::Binding;
            const std::size_t variable = rest.find(" var");
            item.key = rest.substr(0, variable);
            std::size_t position = line + variable + 4;
            if (position < source.size() && source[position] == '<')
                position = source.find('>', position) + 1;
            item.name = identifierAt(source, skipSpaces(source, position));
        } else if (rest.starts_with("var<")) {
            item.kind = ItemKind::Variable;
            const std::size_t close = rest.find('>');
            item.key = rest.substr(0, close + 1);
            item.name = identifierAt(source, skipSpaces(source, line + close + 1));
        } else if (rest.starts_with("@id(") && rest.find(") override ") < end - line) {
            item.kind = ItemKind::Override;
            const std::size_t close = rest.find(')');
            item.key = rest.substr(4, close - 4);
            item.name = identifierAt(source, skipSpaces(source, line + close + 10));
        } else if (rest.starts_with("const ") || rest.starts_with("alias ") || rest.starts_with("override ")) {
            item.kind = ItemKind::Constant;
            item.name = identifierAt(source, skipSpaces(source, line + rest.find(' ')));
        }
        if (!item.name.empty()) {
            item.text = source.substr(line, end - line);
            items.push_back(item);
        }
        line = end + 1;
    }
    return items;
}

//! The entry point and the declarations that it and the functions it calls name.
std::vector<const Item*> findReachable(const std::span<const Item> items, const std::string_view entryPoint) {
    std::unordered_map<std::string_view, const Item*> named;
    for (const Item& item : items)
        named.emplace(item.name, &item);
    const auto entry = named.find(entryPoint);
    if (entry == named.end())
        return {};
    std::vector<const Item*> reached;
    std::set<std::string_view> visited{entryPoint};
    std::vector<const Item*> pending{entry->second};
    while (!pending.empty()) {
        const Item* item = pending.back();
        pending.pop_back();
        reached.push_back(item);
        for (std::size_t index = 0; index < item->text.size();) {
            if (!isIdentifierStart(item->text[index])) {
                index += isIdentifierPart(item->text[index]) ? identifierAt(item->text, index).size() : 1;
                continue;
            }
            const std::string_view word = identifierAt(item->text, index);
            index += word.size();
            if (const auto found = named.find(word); found != named.end() && visited.insert(word).second)
                pending.push_back(found->second);
        }
    }
    return reached;
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\n' || text.front() == '\r' || text.front() == '\t'))
        text.remove_prefix(1);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\n' || text.back() == '\r' || text.back() == '\t' || text.back() == ','))
        text.remove_suffix(1);
    return text;
}

//! The parts of text between the commas outside of brackets.
std::vector<std::string_view> splitList(const std::string_view text) {
    std::vector<std::string_view> parts;
    std::size_t depth = 0;
    std::size_t begin = 0;
    for (std::size_t index = 0; index <= text.size(); ++index) {
        const char c = index < text.size() ? text[index] : ',';
        if (c == '(' || c == '<' || c == '[')
            ++depth;
        else if ((c == ')' || c == '>' || c == ']') && depth > 0)
            --depth;
        else if (c == ',' && depth == 0) {
            if (const std::string_view part = trim(text.substr(begin, index - begin)); !part.empty())
                parts.push_back(part);
            begin = index + 1;
        }
    }
    return parts;
}

//! A name and type pair of a parameter or a struct field, without the attributes before the name.
struct Typed {
    std::string_view name;
    std::string_view type;
};

std::optional<Typed> parseTyped(std::string_view text) {
    while (text.starts_with('@')) {
        std::size_t position = 1 + identifierAt(text, 1).size();
        if (position < text.size() && text[position] == '(')
            position = text.find(')', position) + 1;
        text = trim(text.substr(position));
    }
    const std::size_t colon = text.find(':');
    if (colon == std::string_view::npos)
        return std::nullopt;
    return Typed{trim(text.substr(0, colon)), trim(text.substr(colon + 1))};
}

//! The parameters and the result type of a function declaration.
struct Signature {
    std::vector<Typed> parameters;
    std::string_view result;
    std::size_t body = 0;
};

std::optional<Signature> parseSignature(const std::string_view text) {
    const std::size_t open = text.find('(');
    std::size_t close = open;
    for (std::size_t depth = 0; close < text.size(); ++close)
        if (text[close] == '(')
            ++depth;
        else if (text[close] == ')' && --depth == 0)
            break;
    const std::size_t body = text.find('{', close);
    if (open == std::string_view::npos || close >= text.size() || body == std::string_view::npos)
        return std::nullopt;
    Signature signature;
    for (const std::string_view part : splitList(text.substr(open + 1, close - open - 1))) {
        const std::optional<Typed> parameter = parseTyped(part);
        if (!parameter)
            return std::nullopt;
        signature.parameters.push_back(*parameter);
    }
    const std::string_view tail = trim(text.substr(close + 1, body - close - 1));
    signature.result = tail.starts_with("->") ? trim(tail.substr(2)) : std::string_view();
    signature.body = body;
    return signature;
}

std::vector<Typed> parseFields(const std::string_view text) {
    const std::size_t open = text.find('{');
    const std::size_t close = text.rfind('}');
    std::vector<Typed> fields;
    if (open == std::string_view::npos || close == std::string_view::npos)
        return fields;
    for (const std::string_view part : splitList(text.substr(open + 1, close - open - 1)))
        if (const std::optional<Typed> field = parseTyped(part))
            fields.push_back(*field);
    return fields;
}

std::string withoutSpaces(const std::string_view text) {
    std::string result;
    for (const char c : text)
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t')
            result += c;
    return result;
}

//! Links the declarations of a donor module into a host module; renamed holds the host name of each donor declaration that is used.
class Linker {
public:
    Linker(const std::string_view host, const std::string_view donor, std::string prefix) : hostItems(parseItems(host)), prefix(std::move(prefix)) {
        for (const Item& item : parseItems(donor))
            donorItems.emplace(item.name, item);
    }

    void rename(const std::string_view donorName, std::string hostName) { names.emplace(donorName, std::move(hostName)); }

    std::expected<std::string, Error> resolve(const std::string_view name) {
        if (const auto found = names.find(name); found != names.end() && (done.contains(name) || active.contains(name)))
            return found->second;
        const auto item = donorItems.find(name);
        if (item == donorItems.end())
            return fail(ErrorCode::InvalidShader, std::format("The donor has no declaration {}.", name));
        if (!active.insert(name).second)
            return fail(ErrorCode::InvalidShader, std::format("The donor declaration {} is recursive.", name));
        if (!names.contains(name)) {
            std::expected<std::optional<std::string>, Error> linked = findHost(item->second);
            if (!linked)
                return std::unexpected(std::move(linked.error()));
            if (*linked) {
                active.erase(name);
                done.insert(name);
                names.emplace(name, **linked);
                return **linked;
            }
            names.emplace(name, std::format("{}_{}", prefix, name));
        }
        std::expected<std::string, Error> text = renameText(item->second.text);
        active.erase(name);
        done.insert(name);
        if (!text)
            return text;
        if (item->second.kind == ItemKind::Struct)
            for (const Typed& field : parseFields(item->second.text))
                keptFields.insert(field.name);
        copies += *text;
        copies += "\n\n";
        return names.at(name);
    }

    std::expected<std::string, Error> finish() {
        for (const std::string_view field : keptFields)
            if (const auto found = fields.find(field); found != fields.end() && found->second != field)
                return fail(ErrorCode::InvalidShader, std::format("The donor field {} has two host names.", field));
        return std::move(copies);
    }

private:
    std::expected<std::string, Error> renameText(const std::string_view source) {
        std::string result;
        result.reserve(source.size());
        for (std::size_t index = 0; index < source.size();) {
            if (!isIdentifierStart(source[index])) {
                const bool number = source[index] >= '0' && source[index] <= '9';
                const std::size_t end = number ? index + identifierAt(source, index).size() : index + 1;
                result.append(source.substr(index, end - index));
                index = end;
                continue;
            }
            const std::string_view word = identifierAt(source, index);
            index += word.size();
            if (!result.empty() && result.back() == '.') {
                const auto field = fields.find(word);
                result += field == fields.end() ? word : field->second;
                continue;
            }
            if (!donorItems.contains(word)) {
                result += word;
                continue;
            }
            std::expected<std::string, Error> mapped = resolve(word);
            if (!mapped)
                return mapped;
            result += *mapped;
        }
        return result;
    }

    std::expected<bool, Error> sameType(const std::string_view donorType, const std::string_view hostType) {
        std::expected<std::string, Error> renamed = renameText(donorType);
        if (!renamed)
            return std::unexpected(std::move(renamed.error()));
        return withoutSpaces(*renamed) == withoutSpaces(hostType);
    }

    std::expected<std::optional<std::string>, Error> findHost(const Item& item) {
        for (const Item& host : hostItems) {
            if (host.kind != item.kind)
                continue;
            if (item.kind == ItemKind::Binding) {
                if (host.key == item.key)
                    return std::string(host.name);
                continue;
            }
            if (baseName(host.name) != baseName(item.name) || host.key != item.key)
                continue;
            std::expected<bool, Error> same = matches(item, host);
            if (!same)
                return std::unexpected(std::move(same.error()));
            if (*same)
                return std::string(host.name);
        }
        return std::nullopt;
    }

    std::expected<bool, Error> matches(const Item& item, const Item& host) {
        if (item.kind == ItemKind::Struct) {
            const std::vector<Typed> donorFields = parseFields(item.text);
            const std::vector<Typed> hostFields = parseFields(host.text);
            if (donorFields.size() != hostFields.size())
                return false;
            for (std::size_t index = 0; index < donorFields.size(); ++index) {
                if (baseName(donorFields[index].name) != baseName(hostFields[index].name))
                    return false;
                std::expected<bool, Error> same = sameType(donorFields[index].type, hostFields[index].type);
                if (!same || !*same)
                    return same;
            }
            for (std::size_t index = 0; index < donorFields.size(); ++index) {
                const auto [found, added] = fields.emplace(donorFields[index].name, hostFields[index].name);
                if (!added && found->second != hostFields[index].name)
                    return fail(ErrorCode::InvalidShader, std::format("The donor field {} has two host names.", donorFields[index].name));
            }
            return true;
        }
        if (item.kind == ItemKind::Function) {
            const std::optional<Signature> donorSignature = parseSignature(item.text);
            const std::optional<Signature> hostSignature = parseSignature(host.text);
            if (!donorSignature || !hostSignature || donorSignature->parameters.size() != hostSignature->parameters.size())
                return false;
            for (std::size_t index = 0; index < donorSignature->parameters.size(); ++index) {
                std::expected<bool, Error> same = sameType(donorSignature->parameters[index].type, hostSignature->parameters[index].type);
                if (!same || !*same)
                    return same;
            }
            return sameType(donorSignature->result, hostSignature->result);
        }
        const std::size_t donorName = item.text.find(item.name);
        const std::size_t hostName = host.text.find(host.name);
        return sameType(item.text.substr(donorName + item.name.size()), host.text.substr(hostName + host.name.size()));
    }

    std::vector<Item> hostItems;
    std::unordered_map<std::string_view, Item> donorItems;
    std::string prefix;
    std::unordered_map<std::string_view, std::string> names;
    std::unordered_map<std::string_view, std::string_view> fields;
    std::set<std::string_view> keptFields;
    std::set<std::string_view> active;
    std::set<std::string_view> done;
    std::string copies;
};
}

std::unordered_map<std::string_view, WgslModule::Definition> WgslModule::indexDefinitions() const {
    std::unordered_map<std::string_view, Definition> definitions;
    const std::string_view source = text;
    for (std::size_t line = 0; line < source.size();) {
        const std::string_view rest = source.substr(line);
        const std::size_t keyword = rest.starts_with("fn ") ? 3 : rest.starts_with("struct ") ? 7 : 0;
        if (keyword != 0) {
            const std::string_view name = identifierAt(source, line + keyword);
            if (const auto [found, added] = definitions.try_emplace(baseName(name), Definition{line, name}); !added)
                found->second.name = {};
        }
        const std::size_t next = source.find('\n', line);
        if (next == std::string_view::npos)
            break;
        line = next + 1;
    }
    return definitions;
}

bool WgslModule::hasFunction(const std::string_view name) const {
    const std::unordered_map<std::string_view, Definition> definitions = indexDefinitions();
    const auto found = definitions.find(name);
    return found != definitions.end() && !found->second.name.empty();
}

std::vector<std::uint32_t> WgslModule::listBindings(const std::uint32_t group) const {
    const std::string suffix = std::format(") @group({}) var ", group);
    constexpr std::string_view prefix = "@binding(";
    std::vector<std::uint32_t> bindings;
    const std::string_view source = text;
    for (std::size_t position = findAtLineStart(source, prefix); position != std::string_view::npos;) {
        const std::size_t number = position + prefix.size();
        const std::size_t close = source.find(')', number);
        std::uint32_t binding = 0;
        const bool parsed = std::from_chars(source.data() + number, source.data() + close, binding).ec == std::errc();
        if (parsed && source.substr(close).starts_with(suffix))
            bindings.push_back(binding);
        const std::size_t next = source.find(std::string_view("\n@binding("), number);
        position = next == std::string_view::npos ? next : next + 1;
    }
    return bindings;
}

std::vector<std::uint32_t> WgslModule::listBindings(const std::uint32_t group, const std::string_view entryPoint) const {
    const std::string suffix = std::format(") @group({})", group);
    std::vector<std::uint32_t> bindings;
    const std::vector<Item> items = parseItems(text);
    for (const Item* item : findReachable(items, entryPoint)) {
        if (item->kind != ItemKind::Binding || !item->key.substr(item->key.find(')')).starts_with(suffix))
            continue;
        std::uint32_t binding = 0;
        const std::string_view number = item->key.substr(9);
        std::from_chars(number.data(), number.data() + number.size(), binding);
        bindings.push_back(binding);
    }
    std::ranges::sort(bindings);
    return bindings;
}

std::vector<std::uint32_t> WgslModule::listOverrides(const std::string_view entryPoint) const {
    std::vector<std::uint32_t> ids;
    const std::vector<Item> items = parseItems(text);
    for (const Item* item : findReachable(items, entryPoint)) {
        std::uint32_t id = 0;
        if (item->kind == ItemKind::Override && std::from_chars(item->key.data(), item->key.data() + item->key.size(), id).ec == std::errc())
            ids.push_back(id);
    }
    std::ranges::sort(ids);
    return ids;
}

WgslModule::Declaration WgslModule::findDeclaration(const std::uint32_t group, const std::uint32_t binding) const {
    const std::string prefix = std::format("@binding({}) @group({}) var ", binding, group);
    const std::string_view source = text;
    const std::size_t begin = findAtLineStart(source, prefix);
    if (begin == std::string_view::npos)
        return {};
    const std::size_t lineEnd = std::min(source.find('\n', begin), source.size());
    const std::string_view line = source.substr(begin + prefix.size(), lineEnd - begin - prefix.size());
    const std::size_t colon = line.find(" : ");
    const std::size_t semicolon = line.rfind(';');
    if (colon == std::string_view::npos || semicolon == std::string_view::npos || semicolon < colon)
        return {};
    return {begin, std::min(lineEnd + 1, source.size()), line.substr(0, colon), line.substr(colon + 3, semicolon - colon - 3)};
}

std::expected<void, Error> WgslModule::moveBinding(const std::uint32_t group, const std::uint32_t binding, const std::uint32_t target) {
    const Declaration moved = findDeclaration(group, binding);
    if (moved.begin == std::string::npos)
        return {};
    const Declaration kept = findDeclaration(group, target);
    if (kept.begin == std::string::npos) {
        const std::string from = std::format("@binding({})", binding);
        text.replace(moved.begin, from.size(), std::format("@binding({})", target));
        return {};
    }
    if (kept.type != moved.type)
        return fail(ErrorCode::InvalidShader, std::format("Group {} bindings {} and {} have different types.", group, binding, target));
    const std::string movedName(moved.name);
    const std::string keptName(kept.name);
    text.erase(moved.begin, moved.end - moved.begin);
    text = renameIdentifiers(text, [&](const std::string_view word) { return word == movedName ? std::string_view(keptName) : word; });
    return {};
}

std::expected<void, Error> WgslModule::replaceFunction(const std::string_view name, const std::string_view donor) {
    const std::unordered_map<std::string_view, Definition> definitions = indexDefinitions();
    const auto host = definitions.find(name);
    if (host == definitions.end() || host->second.name.empty())
        return fail(ErrorCode::InvalidShader, std::format("The shader has no function {} to replace.", name));
    const std::size_t hostEnd = findBlockEnd(text, host->second.position);
    const std::size_t donorBegin = findAtLineStart(donor, std::format("fn {}(", name));
    if (donorBegin == std::string_view::npos)
        return fail(ErrorCode::InvalidShader, std::format("The donor has no function {}.", name));
    const std::size_t donorEnd = findBlockEnd(donor, donorBegin);
    if (hostEnd == std::string::npos || donorEnd == std::string_view::npos)
        return fail(ErrorCode::InvalidShader, std::format("The function {} has no closed body.", name));
    //! slangc writes a helper once per specialization, so a name links first to the function that the replaced body calls.
    std::unordered_map<std::string_view, std::string_view> called;
    const std::string_view body = std::string_view(text).substr(host->second.position, hostEnd - host->second.position);
    renameIdentifiers(body, [&](const std::string_view word) {
        if (baseName(word) != word && findAtLineStart(text, std::format("fn {}(", word)) != std::string_view::npos)
            called.try_emplace(baseName(word), word);
        return word;
    });
    const std::string replacement = renameIdentifiers(donor.substr(donorBegin, donorEnd - donorBegin), [&](const std::string_view word) {
        if (const auto call = called.find(word); call != called.end())
            return call->second;
        const auto found = definitions.find(word);
        return found == definitions.end() || found->second.name.empty() ? word : found->second.name;
    });
    text.replace(host->second.position, hostEnd - host->second.position, replacement);
    return {};
}

std::expected<void, Error> WgslModule::addFunction(const std::string_view name, const std::string_view donor, const std::string_view donorName) {
    if (baseName(name) != name)
        return fail(ErrorCode::InvalidArgument, std::format("The function name {} ends in an underscore and digits.", name));
    const std::vector<Item> hostItems = parseItems(text);
    if (std::ranges::any_of(hostItems, [&](const Item& item) { return baseName(item.name) == name; }))
        return fail(ErrorCode::InvalidShader, std::format("The shader already has a declaration {}.", name));
    const std::vector<Item> donorItems = parseItems(donor);
    const auto source = std::ranges::find_if(
        donorItems, [&](const Item& item) { return item.kind == ItemKind::Function && (item.name == donorName || baseName(item.name) == donorName); });
    if (source == donorItems.end())
        return fail(ErrorCode::InvalidShader, std::format("The donor has no function {}.", donorName));
    Linker linker(text, donor, std::string(name));
    linker.rename(source->name, std::string(name));
    if (std::expected<std::string, Error> copied = linker.resolve(source->name); !copied)
        return std::unexpected(std::move(copied.error()));
    std::expected<std::string, Error> copies = linker.finish();
    if (!copies)
        return std::unexpected(std::move(copies.error()));
    text += "\n";
    text += *copies;
    return {};
}

std::expected<void, Error> WgslModule::writeSwitch(const std::string_view name, const std::span<const std::string_view> callees) {
    const std::vector<Item> items = parseItems(text);
    const auto host =
        std::ranges::find_if(items, [&](const Item& item) { return item.kind == ItemKind::Function && (item.name == name || baseName(item.name) == name); });
    if (host == items.end())
        return fail(ErrorCode::InvalidShader, std::format("The shader has no function {} to replace.", name));
    const std::optional<Signature> signature = parseSignature(host->text);
    if (!signature || signature->parameters.size() != 2 || withoutSpaces(signature->parameters[1].type) != withoutSpaces(signature->result))
        return fail(ErrorCode::InvalidShader, std::format("The function {} does not take an index and a payload of its result type.", name));
    const std::string payload(signature->parameters[1].name);
    std::string body = std::format("{{\n    switch {} {{\n", signature->parameters[0].name);
    for (std::size_t index = 0; index < callees.size(); ++index) {
        const auto callee = std::ranges::find_if(items, [&](const Item& item) { return item.kind == ItemKind::Function && item.name == callees[index]; });
        const std::optional<Signature> calleeSignature = callee == items.end() ? std::nullopt : parseSignature(callee->text);
        if (!calleeSignature || calleeSignature->parameters.size() != 1
            || withoutSpaces(calleeSignature->parameters[0].type) != withoutSpaces(signature->result)
            || withoutSpaces(calleeSignature->result) != withoutSpaces(signature->result))
            return fail(ErrorCode::InvalidShader, std::format("The shader has no function {} that takes the payload of {}.", callees[index], name));
        body += std::format("    case {}u: {{\n        return {}({});\n    }}\n", index, callees[index], payload);
    }
    body += std::format("    default: {{\n        return {};\n    }}\n    }}\n}}", payload);
    const std::size_t begin = static_cast<std::size_t>(host->text.data() - text.data());
    const std::size_t end = begin + host->text.size();
    const std::size_t bodyBegin = begin + signature->body;
    text.replace(bodyBegin, end - bodyBegin, body);
    return {};
}
}
