import Foundation

enum MLXHistoryTemplatePolicy {
    /// Resolve model-owned templates at model load. Standard swift-transformers
    /// checkpoints prefer the external Jinja or JSON template. Qwen4's ranks-only
    /// loader instead gives an explicit tokenizer_config template priority.
    struct NativeTemplates {
        let standard: String?
        let toolUse: String?

        func selected(override: String?, hasTools: Bool) -> String? {
            override ?? (hasTools ? toolUse : nil) ?? standard
        }
    }

    static func nativeTemplates(directory: URL) -> NativeTemplates {
        func read(_ name: String) -> Any? {
            guard let data = try? Data(contentsOf: directory.appendingPathComponent(name)),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
            return json["chat_template"]
        }
        let config = read("tokenizer_config.json")
        let jinja = try? String(contentsOf: directory.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        let template: Any?
        if FileManager.default.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path) {
            template = jinja ?? read("chat_template.json") ?? config
        } else {
            template = config ?? jinja ?? read("chat_template.json")
        }
        let named = template as? [[String: Any]]
        func namedTemplate(_ name: String) -> String? {
            named?.first { $0["name"] as? String == name }?["template"] as? String
        }
        return NativeTemplates(standard: template as? String ?? namedTemplate("default"),
                               toolUse: namedTemplate("tool_use"))
    }

    static func applyingDefaults(_ kwargs: [String: any Sendable], template: String?) -> [String: any Sendable] {
        // This controls previous-turn history, not whether the new answer thinks.
        // Only templates exposing this option receive it; explicit server/request
        // choices retain priority. Current-turn reasoning remains template-owned.
        guard template?.contains("preserve_thinking") == true,
              kwargs["preserve_thinking"] == nil else { return kwargs }
        var result = kwargs
        result["preserve_thinking"] = false
        return result
    }
}
