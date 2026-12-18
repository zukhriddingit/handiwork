import Foundation

/// A menu entry deliberately has no steps or parameter values. A full document
/// from an older core lacks step_count and cannot be mistaken for a summary.
public struct SavedReplay: Decodable, Equatable, Sendable {
    public let skillID: String
    public let bundleID: String
    public let version: Int
    public let name: String?
    public let pageOrigin: String?
    public let stepCount: Int
    public let parameterCount: Int

    enum CodingKeys: String, CodingKey {
        case skillID = "skill_id", bundleID = "bundle_id", version, name
        case pageOrigin = "page_origin", stepCount = "step_count", parameterCount = "parameter_count"
    }

    public var canReplay: Bool {
        !skillID.isEmpty && !bundleID.isEmpty && version > 0 && (1...50).contains(stepCount)
    }

    public var title: String {
        let label = (name?.isEmpty == false ? name : nil) ?? skillID
        let count = stepCount == 1 ? "1 step" : "\(stepCount) steps"
        let values = parameterCount > 0 ? ", saved values" : ""
        let origin = pageOrigin.map { " · \($0)" } ?? ""
        let text = "\(label)\(origin) — \(count)\(values)"
        return text.components(separatedBy: .controlCharacters).joined(separator: " ")
    }

    func runBody() throws -> Data {
        guard canReplay else { throw ReplayLibrary.Failure.unavailable }
        let task = (name?.isEmpty == false ? name : nil) ?? skillID
        return try JSONSerialization.data(withJSONObject: [
            "arm": "arm_c_compiled_self_heal", "task_id": task, "prompt": task,
            "bundle_id": bundleID, "skill_id": skillID, "max_steps": max(12, stepCount),
            "autopilot": false, "allow_heal": false, "persist_heal": false, "match_skill": false
        ] as [String: Any])
    }
}

/// Uses the same authenticated local core as the daemon. Never send a local
/// credential to a remote benchmark endpoint or follow a redirect with it.
public struct ReplayLibrary: Sendable {
    public enum Failure: Error { case unavailable, changed, busy }
    let endpoint: URL
    private let session: URLSession

    public init(endpoint: URL = IPCClient.urlFromEnvironment(), timeout: TimeInterval = 3) {
        self.endpoint = endpoint
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = timeout
        config.timeoutIntervalForResource = timeout + 2
        config.httpShouldSetCookies = false
        config.urlCache = nil
        config.connectionProxyDictionary = [:]
        session = URLSession(configuration: config)
    }

    private final class NoRedirect: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask,
                        willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest,
                        completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }

    static func request(_ endpoint: URL, bundleID: String? = nil, skillID: String? = nil, body: Data? = nil,
                        live: Bool = false,
                        environment: [String: String] = ProcessInfo.processInfo.environment) throws -> URLRequest {
        guard var url = URLComponents(url: endpoint, resolvingAgainstBaseURL: false),
              let scheme = url.scheme, ["ws", "wss"].contains(scheme),
              ["localhost", "127.0.0.1", "[::1]", "::1"].contains(url.percentEncodedHost?.lowercased() ?? ""),
              url.user == nil, url.password == nil, url.path == "/ws",
              var request = IPCClient.upgradeRequest(url: endpoint, environment: environment) else {
            throw Failure.unavailable
        }
        url.scheme = scheme == "ws" ? "http" : "https"
        url.path = live ? "/api/live" : (body == nil ? "/api/skills" : "/api/runs")
        url.fragment = nil
        url.queryItems = nil
        if !live && body == nil {
            guard let bundleID, !bundleID.isEmpty else { throw Failure.unavailable }
            var fields = [URLQueryItem(name: "summary", value: "true"),
                          URLQueryItem(name: "bundle_id", value: bundleID)]
            if let skillID { fields.append(URLQueryItem(name: "skill_id", value: skillID)) }
            url.queryItems = fields
            // URLComponents leaves "+" literal, while the core decodes it as a space.
            url.percentEncodedQuery = url.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        }
        guard let target = url.url else { throw Failure.unavailable }
        request.url = target
        if live { request.timeoutInterval = body == nil ? 3 : 17 }
        if let body {
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = body
        }
        return request
    }

    private func send(_ request: URLRequest, expected: Int) async throws -> Data {
        let (data, response) = try await session.data(for: request, delegate: NoRedirect())
        let code = (response as? HTTPURLResponse)?.statusCode
        if code == 409 { throw Failure.busy }
        guard code == expected else { throw Failure.unavailable }
        return data
    }

    static func entries(_ data: Data, for bundle: String) throws -> [SavedReplay] {
        // Older cores may ignore the query. Always enforce app scope locally too.
        try JSONDecoder().decode([SavedReplay].self, from: data).filter { $0.bundleID == bundle }
    }

    func liveDestination() async throws -> LiveDestination {
        let data = try await send(Self.request(endpoint, live: true), expected: 200)
        return try JSONDecoder().decode(LiveDestination.self, from: data)
    }

    func analyze(_ frame: LiveFrame) async throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        let request = try Self.request(endpoint, body: encoder.encode(frame), live: true)
        let data = try await send(request, expected: 200)
        struct Answer: Decodable { let answer: String }
        return try JSONDecoder().decode(Answer.self, from: data).answer
    }

    public func list(for bundle: String, skillID: String? = nil) async throws -> [SavedReplay] {
        let request = try Self.request(endpoint, bundleID: bundle, skillID: skillID)
        let data = try await send(request, expected: 200)
        return try Self.entries(data, for: bundle)
    }

    /// The speculative list has no authority. Check the choice and foreground app
    /// again immediately before requesting an ordinary, Space-gated local replay.
    @MainActor public func start(_ choice: SavedReplay, isCurrent: () -> Bool) async throws {
        guard choice.canReplay && isCurrent() else { throw Failure.changed }
        let current = try await list(for: choice.bundleID, skillID: choice.skillID)
        guard current == [choice], isCurrent(), !Task.isCancelled else { throw Failure.changed }
        let request = try Self.request(endpoint, body: choice.runBody())
        _ = try await send(request, expected: 202)
    }
}
