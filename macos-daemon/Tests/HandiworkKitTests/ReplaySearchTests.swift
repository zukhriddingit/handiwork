import Foundation
@testable import HandiworkKit
import Testing

@Suite("Quick Prompt local replay")
struct ReplaySearchTests {
    func saved(_ name: String?, _ id: String = "one", bundle: String = "video", count: Int = 3) -> SavedReplay {
        SavedReplay(skillID: id, bundleID: bundle, version: 1, name: name,
                    pageOrigin: nil, stepCount: count, parameterCount: 0)
    }

    @Test func dictationAndPartialText() {
        let export = saved("Export my edit")
        let index = ReplaySearch([saved("Export my edit again", "two"), export], bundleID: "video")
        #expect(index.results("   EXPORT   My edit. ").exact == export)
        #expect(index.results("export my edit").matches.first == export)
        #expect(index.results("export").matches.count == 2)
        #expect(index.results("expo").exact == nil)
        #expect(index.results("edit again").exact == nil)
        #expect(index.results("do not export my edit").matches.isEmpty)
        #expect(index.results("export my edit!").exact == nil)
        #expect(index.results("").exact == nil)
    }

    @Test func ambiguityAndScope() {
        let index = ReplaySearch([saved("Zoom in"), saved("Zoom In.", "two"),
                                  saved("Other", bundle: "browser"), saved("Too long", count: 51),
                                  saved(nil, "clip-22")], bundleID: "video")
        #expect(index.results("zoom in").matches.count == 2)
        #expect(index.results("zoom in").exact == nil)
        #expect(index.results("").matches.count == 3)
        #expect(index.results("other").matches.isEmpty)
        #expect(index.results("clip-22").exact?.skillID == "clip-22")
        #expect(index.results("clip 22").exact == nil)
    }

    @Test @MainActor func neverCarryDictationAcrossModes() {
        let model = HUDModel()
        #expect(model.selectedMode == .act)
        model.promptText = "Explain this"
        model.selectedMode = nil
        #expect(model.replayOnly && model.promptText.isEmpty)
        model.promptText = "My private task"
        model.selectedMode = .guide
        #expect(model.promptText.isEmpty)
        #expect(model.selectedMode == .guide)
    }

    @Test func exactChoiceRequiresReviewedLocalReplay() throws {
        let match = try #require(ReplaySearch([saved("Trim")], bundleID: "video").results("Trim.").exact)
        let body = try #require(JSONSerialization.jsonObject(with: match.runBody()) as? [String: Any])
        for key in ["autopilot", "match_skill", "allow_heal", "persist_heal"] {
            #expect(body[key] as? Bool == false)
        }
        #expect(body["skill_id"] as? String == "one")
    }
}
