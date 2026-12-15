import Foundation
@testable import HandiworkKit
import Testing

@Suite("Local replay picker")
struct ReplayLibraryTests {
    let env = ["HANDIWORK_API_TOKEN": "local-test-only"]
    func fixture() throws -> [String: Any] {
        let url = Repo.root.appendingPathComponent("shared/schemas/fixtures/run_examples.json")
        let doc = try Repo.json(url) as! [String: Any]
        return doc["skill_summary"] as! [String: Any]
    }

    @Test("only the current app is offered, and an old full library is refused")
    func appFilter() throws {
        let row = try fixture()
        let data = try JSONSerialization.data(withJSONObject: [row])
        #expect(try ReplayLibrary.entries(data, for: "other").isEmpty)
        let entries = try ReplayLibrary.entries(data, for: row["bundle_id"] as! String)
        let task = try #require(entries.first)
        #expect(task.canReplay)
        #expect(task.title.contains("4 steps"))
        #expect(task.title.contains("saved values"))
        let full = try Repo.json(Repo.root.appendingPathComponent("shared/schemas/fixtures/skill_example.json"))
        let old = try JSONSerialization.data(withJSONObject: [full])
        #expect(throws: (any Error).self) { try ReplayLibrary.entries(old, for: "other") }
    }

    @Test("request uses the canonical contract, asks for approval and cannot learn or repair")
    func explicitTask() throws {
        let data = try JSONSerialization.data(withJSONObject: fixture())
        let entry = try JSONDecoder().decode(SavedReplay.self, from: data)
        let post = try ReplayLibrary.request(IPCClient.defaultURL, body: entry.runBody(), environment: env)
        #expect(post.url?.absoluteString == "http://127.0.0.1:18420/api/runs")
        #expect(post.httpMethod == "POST")
        let json = try JSONSerialization.jsonObject(with: #require(post.httpBody)) as! [String: Any]
        let schema = try MiniSchema(url: Repo.root.appendingPathComponent("shared/schemas/run.schema.json"))
        #expect(schema.errors(json, schema.def("run_request")).isEmpty)
        #expect(json["autopilot"] as? Bool == false)
        #expect(json["allow_heal"] as? Bool == false)
        #expect(json["match_skill"] as? Bool == false)
        #expect(json["bundle_id"] as? String == entry.bundleID)
        #expect(json["skill_id"] as? String == entry.skillID)
    }

    @Test("only local requests may use the token and queries are rebuilt")
    func localOnly() throws {
        for text in ["ws://example.org/ws", "ws://localhost.example/ws", "ws://user@localhost/ws",
                     "http://localhost/ws", "ws://127.0.0.1/elsewhere", "ws://127.0.0.1@remote.invalid/ws"] {
            let url = try #require(URL(string: text))
            #expect(throws: ReplayLibrary.Failure.self) {
                try ReplayLibrary.request(url, bundleID: "com.example.App", environment: env)
            }
        }
        let endpoint = try #require(URL(string: "ws://127.0.0.1:20480/ws?token=ignore#fragment"))
        let request = try ReplayLibrary.request(endpoint, bundleID: "com.example.App", environment: env)
        #expect(request.httpMethod == "GET")
        #expect(request.url?.absoluteString == "http://127.0.0.1:20480/api/skills?summary=true&bundle_id=com.example.App")
        #expect(request.value(forHTTPHeaderField: "x-handiwork-token") == env["HANDIWORK_API_TOKEN"])
    }

    @Test("require an app on both the initial list and selection recheck")
    func scopedQuery() throws {
        let endpoint = IPCClient.defaultURL
        for bundle in [nil, ""] as [String?] {
            #expect(throws: ReplayLibrary.Failure.self) {
                try ReplayLibrary.request(endpoint, bundleID: bundle, environment: env)
            }
        }
        let file = Repo.root.appendingPathComponent("shared/schemas/fixtures/run_examples.json")
        let doc = try Repo.json(file) as! [String: Any]
        let example = try #require(doc["skills_query"] as? [String: Any])
        let row = try fixture()
        let request = try ReplayLibrary.request(endpoint, bundleID: row["bundle_id"] as? String,
                                                skillID: row["skill_id"] as? String, environment: env)
        let url = try #require(request.url)
        let items = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems)
        #expect(items.count == example.count)
        #expect(Set(items.map(\.name)) == Set(example.keys))
        for item in items {
            if item.name == "summary" {
                #expect(item.value == "true" && example["summary"] as? Bool == true)
            } else {
                #expect(item.value == example[item.name] as? String)
            }
        }
        let special = try ReplayLibrary.request(endpoint, bundleID: "sample+app&skill_id=x", environment: env)
        #expect(special.url?.query == "summary=true&bundle_id=sample%2Bapp%26skill_id%3Dx")
    }

    @Test("do not start a partial replay above the limit or send an empty skill")
    func invalidEntry() throws {
        for (key, value) in ["step_count": 51, "skill_id": "", "bundle_id": "", "version": 0] as [String: Any] {
            var row = try fixture()
            row[key] = value
            let bytes = try JSONSerialization.data(withJSONObject: row)
            let entry = try JSONDecoder().decode(SavedReplay.self, from: bytes)
            #expect(!entry.canReplay)
            #expect(throws: ReplayLibrary.Failure.self) { try entry.runBody() }
        }
    }
}
