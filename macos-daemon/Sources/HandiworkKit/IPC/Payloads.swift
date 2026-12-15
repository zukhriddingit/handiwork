import Foundation

// Payload models for every message in shared/schemas/ipc.schema.json.
// Swift -> Python payloads encode exactly the schema's keys; nullable keys are written as null,
// non-nullable optional keys are omitted when absent.
// Python -> Swift payloads decode leniently: an optional key may be missing or null, and
// documented defaults are applied.

// MARK: - Swift -> Python

public struct ScreenInfo: Codable, Sendable, Equatable {
    /// Frame in CoreGraphics global points.
    public var frame: IPCRect
    public var scale: Double
    public var isMain: Bool

    public init(frame: IPCRect, scale: Double, isMain: Bool) {
        self.frame = frame
        self.scale = scale
        self.isMain = isMain
    }

    enum CodingKeys: String, CodingKey {
        case frame, scale
        case isMain = "is_main"
    }
}

public struct HelloPayload: Codable, Sendable, Equatable {
    public var daemonVersion: String
    public var axTrusted: Bool
    public var screenCaptureOK: Bool
    public var requiresObservationID: Bool?
    public var autopilotAllowed: Bool? // Absent in pre-release fixtures.
    public var screens: [ScreenInfo]

    public init(daemonVersion: String, axTrusted: Bool, screenCaptureOK: Bool, screens: [ScreenInfo], autopilotAllowed: Bool = false) {
        self.daemonVersion = daemonVersion
        self.axTrusted = axTrusted
        self.screenCaptureOK = screenCaptureOK
        self.screens = screens
        self.requiresObservationID = true
        self.autopilotAllowed = autopilotAllowed
    }

    enum CodingKeys: String, CodingKey {
        case daemonVersion = "daemon_version"
        case axTrusted = "ax_trusted"
        case screenCaptureOK = "screen_capture_ok"
        case screens
        case requiresObservationID = "requires_observation_id"
        case autopilotAllowed = "autopilot_allowed"
    }
}

public struct CursorContextTickPayload: Codable, Sendable, Equatable {
    public var x: Double
    public var y: Double
    public var bundleID: String
    public var appName: String?
    public var windowTitle: String?
    public var axNodeUnderCursor: AXNode?
    /// Nearest parent first, at most 5.
    public var axAncestors: [AXNode]
    public var frustrationScore: Double
    /// What is behind the score (optional on the wire: an older daemon sends none).
    public var frustrationSignals: FrustrationSignalsPayload?
    /// The element under the most recent physical press inside the frustration window.
    public var pressedNode: AXNode?

    public init(
        x: Double, y: Double, bundleID: String, appName: String?, windowTitle: String?,
        axNodeUnderCursor: AXNode?, axAncestors: [AXNode], frustrationScore: Double,
        frustrationSignals: FrustrationSignalsPayload? = nil, pressedNode: AXNode? = nil
    ) {
        self.x = x
        self.y = y
        self.bundleID = bundleID
        self.appName = appName
        self.windowTitle = windowTitle
        self.axNodeUnderCursor = axNodeUnderCursor
        self.axAncestors = axAncestors
        self.frustrationScore = frustrationScore
        self.frustrationSignals = frustrationSignals
        self.pressedNode = pressedNode
    }

    enum CodingKeys: String, CodingKey {
        case x, y
        case bundleID = "bundle_id"
        case appName = "app_name"
        case windowTitle = "window_title"
        case axNodeUnderCursor = "ax_node_under_cursor"
        case axAncestors = "ax_ancestors"
        case frustrationScore = "frustration_score"
        case frustrationSignals = "frustration_signals"
        case pressedNode = "pressed_node"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        x = try c.decode(Double.self, forKey: .x)
        y = try c.decode(Double.self, forKey: .y)
        bundleID = try c.decode(String.self, forKey: .bundleID)
        appName = try c.decodeIfPresent(String.self, forKey: .appName)
        windowTitle = try c.decodeIfPresent(String.self, forKey: .windowTitle)
        axNodeUnderCursor = try c.decodeIfPresent(AXNode.self, forKey: .axNodeUnderCursor)
        axAncestors = try c.decodeIfPresent([AXNode].self, forKey: .axAncestors) ?? []
        frustrationScore = try c.decode(Double.self, forKey: .frustrationScore)
        frustrationSignals = try c.decodeIfPresent(FrustrationSignalsPayload.self, forKey: .frustrationSignals)
        pressedNode = try c.decodeIfPresent(AXNode.self, forKey: .pressedNode)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(JSONSafe.number(x), forKey: .x)
        try c.encode(JSONSafe.number(y), forKey: .y)
        try c.encode(bundleID, forKey: .bundleID)
        try c.encode(appName, forKey: .appName)
        try c.encode(windowTitle, forKey: .windowTitle)
        try c.encode(axNodeUnderCursor?.detached, forKey: .axNodeUnderCursor)
        try c.encode(axAncestors.prefix(5).map(\.detached), forKey: .axAncestors)
        try c.encode(min(1, max(0, JSONSafe.number(frustrationScore))), forKey: .frustrationScore)
        try c.encodeIfPresent(frustrationSignals, forKey: .frustrationSignals)
        if frustrationSignals != nil { try c.encode(pressedNode?.detached, forKey: .pressedNode) }
    }
}

/// `$defs/cursor_context_tick/properties/frustration_signals`: each signal 0...1.
public struct FrustrationSignalsPayload: Codable, Sendable, Equatable {
    public var undo: Double
    public var hover: Double
    public var appSwitch: Double
    public var blockedPress: Double
    public var repeatPress: Double

    public init(_ s: FrustrationScorer.Signals) {
        undo = s.undo
        hover = s.hover
        appSwitch = s.appSwitch
        blockedPress = s.blockedPress
        repeatPress = s.repeatPress
    }

    enum CodingKeys: String, CodingKey {
        case undo, hover
        case appSwitch = "app_switch"
        case blockedPress = "blocked_press"
        case repeatPress = "repeat_press"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        func unit(_ v: Double) -> Double { min(1, max(0, JSONSafe.number(v))) }
        try c.encode(unit(undo), forKey: .undo)
        try c.encode(unit(hover), forKey: .hover)
        try c.encode(unit(appSwitch), forKey: .appSwitch)
        try c.encode(unit(blockedPress), forKey: .blockedPress)
        try c.encode(unit(repeatPress), forKey: .repeatPress)
    }
}

/// `$defs/observation`.
public struct ObservationPayload: Codable, Sendable, Equatable {
    public var bundleID: String
    public var appName: String?
    public var windowTitle: String?
    public var windowFrame: IPCRect?
    public var axTreeJSON: AXTree?
    public var windowB64: String?
    public var windowImageSize: IPCSize?
    public var cropB64: String?
    public var cropFrame: IPCRect?
    /// Not nullable in the schema: omitted when there is no image.
    public var imageMediaType: ImageMediaType?
    public var screenScale: Double
    public var cursor: IPCPoint
    /// The front window's number in the window server (`window_number`): two windows of one app
    /// that share a title and a frame still differ here.
    public var capturedPID: pid_t?
    public var observationID: String?
    public var windowNumber: Int?
    public var pageOrigin: String?

    public init(
        bundleID: String, appName: String? = nil, windowTitle: String? = nil, windowFrame: IPCRect? = nil,
        axTreeJSON: AXTree? = nil, windowB64: String? = nil, windowImageSize: IPCSize? = nil,
        cropB64: String? = nil, cropFrame: IPCRect? = nil, imageMediaType: ImageMediaType? = nil,
        screenScale: Double, cursor: IPCPoint, windowNumber: Int? = nil, pageOrigin: String? = nil,
        capturedPID: pid_t? = nil, observationID: String? = nil
    ) {
        self.bundleID = bundleID
        self.appName = appName
        self.windowTitle = windowTitle
        self.windowFrame = windowFrame
        self.axTreeJSON = axTreeJSON
        self.windowB64 = windowB64
        self.windowImageSize = windowImageSize
        self.cropB64 = cropB64
        self.cropFrame = cropFrame
        self.imageMediaType = imageMediaType
        self.screenScale = screenScale
        self.cursor = cursor
        self.windowNumber = windowNumber
        self.capturedPID = capturedPID
        self.observationID = observationID
        self.pageOrigin = pageOrigin
    }

    enum CodingKeys: String, CodingKey {
        case bundleID = "bundle_id"
        case appName = "app_name"
        case windowTitle = "window_title"
        case windowFrame = "window_frame"
        case capturedPID = "captured_pid"
        case observationID = "observation_id"
        case windowNumber = "window_number"
        case pageOrigin = "page_origin"
        case axTreeJSON = "ax_tree_json"
        case windowB64 = "window_b64"
        case windowImageSize = "window_image_size"
        case cropB64 = "crop_b64"
        case cropFrame = "crop_frame"
        case imageMediaType = "image_media_type"
        case screenScale = "screen_scale"
        case cursor
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(bundleID, forKey: .bundleID)
        try c.encode(appName, forKey: .appName)
        try c.encode(windowTitle, forKey: .windowTitle)
        try c.encode(windowFrame, forKey: .windowFrame)
        try c.encode(axTreeJSON, forKey: .axTreeJSON)
        try c.encode(windowB64, forKey: .windowB64)
        try c.encode(windowImageSize, forKey: .windowImageSize)
        try c.encode(cropB64, forKey: .cropB64)
        try c.encode(cropFrame, forKey: .cropFrame)
        try c.encodeIfPresent(imageMediaType, forKey: .imageMediaType)
        try c.encode(JSONSafe.number(screenScale), forKey: .screenScale)
        try c.encode(cursor, forKey: .cursor)
        try c.encode(pageOrigin, forKey: .pageOrigin)
        try c.encodeIfPresent(capturedPID, forKey: .capturedPID)
        try c.encodeIfPresent(observationID, forKey: .observationID)
        try c.encodeIfPresent(windowNumber.map { max(0, $0) }, forKey: .windowNumber)
    }
}

public struct UserInvokePayload: Codable, Sendable, Equatable {
    public var mode: InvokeMode
    public var prompt: String
    public var cursor: IPCPoint
    public var autopilot: Bool
    public var observation: ObservationPayload?

    public init(mode: InvokeMode, prompt: String, cursor: IPCPoint, autopilot: Bool = false, observation: ObservationPayload? = nil) {
        self.mode = mode
        self.prompt = prompt
        self.cursor = cursor
        self.autopilot = autopilot
        self.observation = observation
    }

    enum CodingKeys: String, CodingKey {
        case mode, prompt, cursor, autopilot, observation
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        mode = try c.decode(InvokeMode.self, forKey: .mode)
        prompt = try c.decode(String.self, forKey: .prompt)
        cursor = try c.decode(IPCPoint.self, forKey: .cursor)
        autopilot = try c.decodeIfPresent(Bool.self, forKey: .autopilot) ?? false
        observation = try c.decodeIfPresent(ObservationPayload.self, forKey: .observation)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(mode, forKey: .mode)
        try c.encode(prompt, forKey: .prompt)
        try c.encode(cursor, forKey: .cursor)
        try c.encode(autopilot, forKey: .autopilot)
        try c.encode(observation, forKey: .observation)
    }
}

public struct ExecutionResultPayload: Codable, Sendable, Equatable {
    public var planID: String
    public var stepID: String
    public var ok: Bool
    public var errorCode: ExecutionErrorCode?
    public var postAXHash: String?
    public var elapsedMs: Double

    public init(planID: String, stepID: String, ok: Bool, errorCode: ExecutionErrorCode?, postAXHash: String?, elapsedMs: Double) {
        self.planID = planID
        self.stepID = stepID
        self.ok = ok
        self.errorCode = errorCode
        self.postAXHash = postAXHash
        self.elapsedMs = elapsedMs
    }

    enum CodingKeys: String, CodingKey {
        case planID = "plan_id"
        case stepID = "step_id"
        case ok
        case errorCode = "error_code"
        case postAXHash = "post_ax_hash"
        case elapsedMs = "elapsed_ms"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(planID, forKey: .planID)
        try c.encode(stepID, forKey: .stepID)
        try c.encode(ok, forKey: .ok)
        try c.encode(errorCode, forKey: .errorCode)
        try c.encode(postAXHash, forKey: .postAXHash)
        try c.encode(max(0, JSONSafe.number(elapsedMs)), forKey: .elapsedMs)
    }
}

public enum HoldReason: String, Codable, Sendable {
    case destructive, notice, changed
    case autopilotOff = "autopilot_off"
    case sensitiveApp = "sensitive_app"
    case unknownApp = "unknown_app"
}

public struct UserConfirmPlanPayload: Codable, Sendable, Equatable {
    public var planID: String
    public var approved: Bool
    /// Not nullable in the schema: omitted when absent.
    public var reason: ConfirmReason?
    public var heldFor: HoldReason?

    public init(planID: String, approved: Bool, reason: ConfirmReason?, heldFor: HoldReason? = nil) {
        self.planID = planID
        self.approved = approved
        self.reason = reason
        self.heldFor = heldFor
    }

    enum CodingKeys: String, CodingKey {
        case planID = "plan_id"
        case approved, reason
        case heldFor = "held_for"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(planID, forKey: .planID)
        try c.encode(approved, forKey: .approved)
        try c.encodeIfPresent(heldFor, forKey: .heldFor)
        try c.encodeIfPresent(reason, forKey: .reason)
    }
}

public struct RecordedActionPayload: Codable, Sendable, Equatable {
    public var seq: Int
    public var actionType: ActionType
    public var x: Double?
    public var y: Double?
    public var key: String?
    public var text: String?
    public var modifiers: [Modifier]
    public var dx: Double?
    public var dy: Double?
    public var toX: Double?
    public var toY: Double?
    public var durationMs: Int?
    public var holdMs: Int?
    public var axSelector: AXSelector?
    public var axNode: AXNode?
    public var anchorCropB64: String?
    public var toAXSelector: AXSelector?
    public var toAXNode: AXNode?
    public var toAnchorCropB64: String?
    public var bundleID: String
    public var windowTitle: String?
    public var windowFrame: IPCRect?
    public var pageOrigin: String?

    public init(
        seq: Int, actionType: ActionType, x: Double? = nil, y: Double? = nil, key: String? = nil,
        text: String? = nil, modifiers: [Modifier] = [], dx: Double? = nil, dy: Double? = nil,
        toX: Double? = nil, toY: Double? = nil, durationMs: Int? = nil, holdMs: Int? = nil,
        toAXSelector: AXSelector? = nil, toAXNode: AXNode? = nil, toAnchorCropB64: String? = nil,
        axSelector: AXSelector? = nil, axNode: AXNode? = nil, anchorCropB64: String? = nil,
        bundleID: String, windowTitle: String? = nil, windowFrame: IPCRect? = nil, pageOrigin: String? = nil
    ) {
        self.seq = seq
        self.actionType = actionType
        self.x = x
        self.y = y
        self.key = key
        self.text = text
        self.modifiers = modifiers
        self.dx = dx
        self.dy = dy
        self.toX = toX
        self.toY = toY
        self.durationMs = durationMs
        self.holdMs = holdMs
        self.axSelector = axSelector
        self.axNode = axNode
        self.anchorCropB64 = anchorCropB64
        self.toAXSelector = toAXSelector
        self.toAXNode = toAXNode
        self.toAnchorCropB64 = toAnchorCropB64
        self.bundleID = bundleID
        self.windowTitle = windowTitle
        self.windowFrame = windowFrame
        self.pageOrigin = pageOrigin
    }

    enum CodingKeys: String, CodingKey {
        case seq
        case actionType = "action_type"
        case x, y, key, text, modifiers, dx, dy
        case toX = "to_x", toY = "to_y", durationMs = "duration_ms", holdMs = "hold_ms"
        case axSelector = "ax_selector"
        case axNode = "ax_node"
        case anchorCropB64 = "anchor_crop_b64"
        case toAXSelector = "to_ax_selector", toAXNode = "to_ax_node", toAnchorCropB64 = "to_anchor_crop_b64"
        case bundleID = "bundle_id"
        case windowTitle = "window_title"
        case windowFrame = "window_frame"
        case pageOrigin = "page_origin"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        seq = try c.decode(Int.self, forKey: .seq)
        actionType = try c.decode(ActionType.self, forKey: .actionType)
        x = try c.decodeIfPresent(Double.self, forKey: .x)
        y = try c.decodeIfPresent(Double.self, forKey: .y)
        key = try c.decodeIfPresent(String.self, forKey: .key)
        text = try c.decodeIfPresent(String.self, forKey: .text)
        modifiers = try c.decodeIfPresent([Modifier].self, forKey: .modifiers) ?? []
        dx = try c.decodeIfPresent(Double.self, forKey: .dx)
        dy = try c.decodeIfPresent(Double.self, forKey: .dy)
        toX = try c.decodeIfPresent(Double.self, forKey: .toX)
        toY = try c.decodeIfPresent(Double.self, forKey: .toY)
        durationMs = c.contains(.durationMs) ? try c.decode(Int.self, forKey: .durationMs) : nil
        holdMs = c.contains(.holdMs) ? try c.decode(Int.self, forKey: .holdMs) : nil
        axSelector = try c.decodeIfPresent(AXSelector.self, forKey: .axSelector)
        axNode = try c.decodeIfPresent(AXNode.self, forKey: .axNode)
        anchorCropB64 = try c.decodeIfPresent(String.self, forKey: .anchorCropB64)
        toAXSelector = try c.decodeIfPresent(AXSelector.self, forKey: .toAXSelector)
        toAXNode = try c.decodeIfPresent(AXNode.self, forKey: .toAXNode)
        toAnchorCropB64 = try c.decodeIfPresent(String.self, forKey: .toAnchorCropB64)
        bundleID = try c.decode(String.self, forKey: .bundleID)
        windowTitle = try c.decodeIfPresent(String.self, forKey: .windowTitle)
        pageOrigin = try c.decodeIfPresent(String.self, forKey: .pageOrigin)
        windowFrame = try c.decodeIfPresent(IPCRect.self, forKey: .windowFrame)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(max(0, seq), forKey: .seq)
        try c.encode(actionType, forKey: .actionType)
        try c.encode(JSONSafe.number(x), forKey: .x)
        try c.encode(JSONSafe.number(y), forKey: .y)
        try c.encode(key, forKey: .key)
        try c.encode(text, forKey: .text)
        try c.encode(Modifier.ordered(Set(modifiers)), forKey: .modifiers)
        try c.encode(JSONSafe.number(dx), forKey: .dx)
        try c.encode(JSONSafe.number(dy), forKey: .dy)
        try c.encode(axSelector, forKey: .axSelector)
        try c.encode(axNode?.detached, forKey: .axNode)
        try c.encode(anchorCropB64, forKey: .anchorCropB64)
        try c.encode(toAXSelector, forKey: .toAXSelector)
        try c.encode(toAXNode?.detached, forKey: .toAXNode)
        try c.encode(toAnchorCropB64, forKey: .toAnchorCropB64)
        try c.encodeIfPresent(toX, forKey: .toX)
        try c.encodeIfPresent(toY, forKey: .toY)
        try c.encodeIfPresent(durationMs, forKey: .durationMs)
        try c.encodeIfPresent(holdMs, forKey: .holdMs)
        try c.encode(bundleID, forKey: .bundleID)
        try c.encode(windowTitle, forKey: .windowTitle)
        try c.encode(pageOrigin, forKey: .pageOrigin)
        try c.encode(windowFrame, forKey: .windowFrame)
    }
}

/// `$defs/ghost_guide_advanced`: the user clicked while a ghost-guide step was showing.
public struct GhostGuideAdvancedPayload: Codable, Sendable, Equatable {
    public var stepID: String
    /// True when the click landed inside the step's bbox.
    public var clickedInside: Bool
    public var x: Double?
    public var y: Double?

    public init(stepID: String, clickedInside: Bool, x: Double?, y: Double?) {
        self.stepID = stepID
        self.clickedInside = clickedInside
        self.x = x
        self.y = y
    }

    enum CodingKeys: String, CodingKey {
        case stepID = "step_id"
        case clickedInside = "clicked_inside"
        case x, y
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(stepID, forKey: .stepID)
        try c.encode(clickedInside, forKey: .clickedInside)
        try c.encode(JSONSafe.number(x), forKey: .x)
        try c.encode(JSONSafe.number(y), forKey: .y)
    }
}

/// `$defs/error`, either direction.
public struct ErrorPayload: Codable, Sendable, Equatable {
    public var code: String
    public var message: String

    public init(code: String, message: String) {
        self.code = code
        self.message = message
    }
}

// MARK: - Python -> Swift

public struct HUDTooltipPayload: Codable, Sendable, Equatable {
    public var x: Double
    public var y: Double
    public var title: String
    public var markdownBody: String
    public var confidence: Double?
    public var memoryHint: String?

    public init(x: Double, y: Double, title: String, markdownBody: String, confidence: Double? = nil, memoryHint: String? = nil) {
        self.x = x
        self.y = y
        self.title = title
        self.markdownBody = markdownBody
        self.confidence = confidence
        self.memoryHint = memoryHint
    }

    enum CodingKeys: String, CodingKey {
        case x, y, title
        case markdownBody = "markdown_body"
        case confidence
        case memoryHint = "memory_hint"
    }
}

public struct PlanStep: Codable, Sendable, Equatable {
    public var stepID: String
    public var text: String?
    public var key: String?
    public var modifiers: [Modifier]?
    public var dx: Double?
    public var dy: Double?
    public var toX: Double?
    public var toY: Double?
    public var durationMs: Int?
    public var holdMs: Int?
    /// 1-based number drawn on the reticle.
    public var index: Int
    public var x: Double?
    public var y: Double?
    public var bbox: IPCRect?
    public var toBBox: IPCRect?
    var dropPoint: CGPoint? {
        guard action == .drag, let toX, let toY else { return nil }
        return CGPoint(x: toX, y: toY)
    }
    public var action: ActionType
    public var label: String
    public var riskLevel: RiskLevel

    public init(
        stepID: String, index: Int, x: Double? = nil, y: Double? = nil, bbox: IPCRect? = nil,
        toX: Double? = nil, toY: Double? = nil, toBBox: IPCRect? = nil, durationMs: Int? = nil, holdMs: Int? = nil,
        action: ActionType, label: String, riskLevel: RiskLevel
    ) {
        self.stepID = stepID
        self.index = index
        self.x = x
        self.y = y
        self.bbox = bbox
        self.toBBox = toBBox
        self.toX = toX
        self.toY = toY
        self.durationMs = durationMs
        self.holdMs = holdMs
        self.action = action
        self.label = label
        self.riskLevel = riskLevel
    }

    enum CodingKeys: String, CodingKey {
        case stepID = "step_id"
        case toBBox = "to_bbox"
        case index, x, y, bbox, action, label, text, key, modifiers, dx, dy
        case toX = "to_x", toY = "to_y", durationMs = "duration_ms", holdMs = "hold_ms"
        case riskLevel = "risk_level"
    }

    var displayLabel: String {
        switch action {
        case .type:
            return text.map { "\(label) · " + String(reflecting: $0) } ?? label
        case .hotkey:
            let keys = (modifiers ?? []).map(\.rawValue) + [key].compactMap { $0 }
            return keys.isEmpty ? label : "\(label) · " + keys.joined(separator: "+")
        case .scroll:
            return "\(label) · (\(dx ?? 0), \(dy ?? 0))"
        default:
            return label
        }
    }

    /// The point the flight path passes through: x,y when given, otherwise the bbox center.
    public var targetPoint: IPCPoint? {
        if let x, let y { return IPCPoint(x: x, y: y) }
        return bbox?.center
    }
}

public struct FlightPathPreviewPayload: Codable, Sendable, Equatable {
    public var discardedRequestIDs: [String]?
    public var observationID: String?
    public var planID: String
    public var source: PlanSource
    public var estimatedMs: Double?
    public var autoConfirm: Bool
    public var notice: String?
    public var steps: [PlanStep]

    public init(planID: String, source: PlanSource, estimatedMs: Double? = nil, autoConfirm: Bool = false, steps: [PlanStep], notice: String? = nil) {
        self.planID = planID
        self.source = source
        self.estimatedMs = estimatedMs
        self.autoConfirm = autoConfirm
        self.notice = notice
        self.steps = steps
    }

    enum CodingKeys: String, CodingKey {
        case discardedRequestIDs = "discarded_request_ids"
        case observationID = "observation_id"
        case planID = "plan_id"
        case source
        case estimatedMs = "estimated_ms"
        case autoConfirm = "auto_confirm"
        case notice
        case steps
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if c.contains(.discardedRequestIDs) {
            let ids = try c.decode([String].self, forKey: .discardedRequestIDs)
            guard ids.count <= 32, ids.allSatisfy({ !$0.isEmpty }), Set(ids).count == ids.count else {
                throw DecodingError.dataCorruptedError(
                    forKey: .discardedRequestIDs, in: c,
                    debugDescription: "Expected at most 32 distinct nonempty request IDs")
            }
            discardedRequestIDs = ids
        }
        observationID = try c.decodeIfPresent(String.self, forKey: .observationID)
        planID = try c.decode(String.self, forKey: .planID)
        source = try c.decode(PlanSource.self, forKey: .source)
        estimatedMs = try c.decodeIfPresent(Double.self, forKey: .estimatedMs)
        notice = try c.decodeIfPresent(String.self, forKey: .notice)
        autoConfirm = try c.decodeIfPresent(Bool.self, forKey: .autoConfirm) ?? false
        steps = try c.decode([PlanStep].self, forKey: .steps)
    }

    public var hasDestructiveStep: Bool {
        steps.contains { $0.riskLevel == .destructive }
    }
}

public struct ExecuteStepPayload: Codable, Sendable, Equatable {
    public var observationID: String?
    public var previewID: String?
    public var planID: String
    public var stepID: String
    public var action: ActionType
    public var x: Double?
    public var y: Double?
    public var text: String?
    public var key: String?
    public var modifiers: [Modifier]
    public var dx: Double?
    public var dy: Double?
    public var toX: Double?
    public var toY: Double?
    public var durationMs: Int?
    public var holdMs: Int?
    /// Absent in the message means `safe`.
    public var riskLevel: RiskLevel
    /// Absent in the message means `false`.
    public var confirmed: Bool
    public var includePostAXHash = true
    /// A typing step only: the element the core verified the step's field on (`field_identity`).
    /// When present, typing goes only into the element that matches it.
    public var field: FieldIdentity?

    public init(
        planID: String, stepID: String, action: ActionType, x: Double? = nil, y: Double? = nil,
        text: String? = nil, key: String? = nil, modifiers: [Modifier] = [], dx: Double? = nil,
        dy: Double? = nil, toX: Double? = nil, toY: Double? = nil, durationMs: Int? = nil, holdMs: Int? = nil,
        riskLevel: RiskLevel = .safe, confirmed: Bool = false, field: FieldIdentity? = nil
    ) {
        self.planID = planID
        self.stepID = stepID
        self.action = action
        self.x = x
        self.y = y
        self.text = text
        self.key = key
        self.modifiers = modifiers
        self.dx = dx
        self.dy = dy
        self.toX = toX
        self.toY = toY
        self.durationMs = durationMs
        self.holdMs = holdMs
        self.riskLevel = riskLevel
        self.confirmed = confirmed
        self.field = field
    }

    enum CodingKeys: String, CodingKey {
        case observationID = "observation_id"
        case planID = "plan_id"
        case stepID = "step_id"
        case previewID = "preview_id"
        case action, x, y, text, key, modifiers, dx, dy
        case toX = "to_x", toY = "to_y", durationMs = "duration_ms", holdMs = "hold_ms"
        case riskLevel = "risk_level"
        case confirmed, field
        case includePostAXHash = "include_post_ax_hash"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        previewID = try c.decodeIfPresent(String.self, forKey: .previewID)
        observationID = try c.decodeIfPresent(String.self, forKey: .observationID)
        planID = try c.decode(String.self, forKey: .planID)
        stepID = try c.decode(String.self, forKey: .stepID)
        action = try c.decode(ActionType.self, forKey: .action)
        x = try c.decodeIfPresent(Double.self, forKey: .x)
        y = try c.decodeIfPresent(Double.self, forKey: .y)
        text = try c.decodeIfPresent(String.self, forKey: .text)
        key = try c.decodeIfPresent(String.self, forKey: .key)
        modifiers = try c.decodeIfPresent([Modifier].self, forKey: .modifiers) ?? []
        dx = try c.decodeIfPresent(Double.self, forKey: .dx)
        dy = try c.decodeIfPresent(Double.self, forKey: .dy)
        toX = try c.decodeIfPresent(Double.self, forKey: .toX)
        toY = try c.decodeIfPresent(Double.self, forKey: .toY)
        durationMs = c.contains(.durationMs) ? try c.decode(Int.self, forKey: .durationMs) : nil
        holdMs = c.contains(.holdMs) ? try c.decode(Int.self, forKey: .holdMs) : nil
        riskLevel = try c.decodeIfPresent(RiskLevel.self, forKey: .riskLevel) ?? .safe
        confirmed = try c.decodeIfPresent(Bool.self, forKey: .confirmed) ?? false
        if c.contains(.includePostAXHash) {
            includePostAXHash = try c.decode(Bool.self, forKey: .includePostAXHash)
        }
        field = try c.decodeIfPresent(FieldIdentity.self, forKey: .field)
        if action == .drag || action == .hover, let problem = StepValidator.problem(with: self) {
            throw DecodingError.dataCorruptedError(forKey: .action, in: c, debugDescription: problem)
        }
    }

    public var point: IPCPoint? {
        guard let x, let y else { return nil }
        return IPCPoint(x: x, y: y)
    }
}

/// `field_identity`: one element as an `ax_tree` listed it, copied unchanged from that node. Every
/// key is in the message, null when the node had none (a missing key is a malformed step).
public struct FieldIdentity: Codable, Sendable, Equatable {
    public var identifier: String?
    public var role: String
    public var subrole: String?
    public var title: String?
    public var description: String?
    /// Global top-left points.
    public var frame: IPCRect?

    public init(identifier: String? = nil, role: String, subrole: String? = nil, title: String? = nil,
                description: String? = nil, frame: IPCRect?) {
        self.identifier = identifier
        self.role = role
        self.subrole = subrole
        self.title = title
        self.description = description
        self.frame = frame
    }

    /// The identity of a tree node (what the core copies from its look).
    public init(_ node: AXNode) {
        self.init(identifier: node.identifier, role: node.role, subrole: node.subrole, title: node.title,
                  description: node.description, frame: node.frame)
    }

    enum CodingKeys: String, CodingKey {
        case identifier, role, subrole, title, description, frame
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        // `decode` of an optional type still requires the key: null is a value, absence is not.
        identifier = try c.decode(String?.self, forKey: .identifier)
        role = try c.decode(String.self, forKey: .role)
        subrole = try c.decode(String?.self, forKey: .subrole)
        title = try c.decode(String?.self, forKey: .title)
        description = try c.decode(String?.self, forKey: .description)
        frame = try c.decode(IPCRect?.self, forKey: .frame)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(identifier, forKey: .identifier)
        try c.encode(role, forKey: .role)
        try c.encode(subrole, forKey: .subrole)
        try c.encode(title, forKey: .title)
        try c.encode(description, forKey: .description)
        try c.encode(frame, forKey: .frame)
    }

    /// One line for the log.
    public var summary: String {
        let f = frame.map { "(\(Int($0.x.rounded())), \(Int($0.y.rounded())), \(Int($0.w.rounded())) x \(Int($0.h.rounded())))" } ?? "no frame"
        return "\(role) id '\(identifier ?? "")' '\(title ?? "")' '\(description ?? "")' at \(f)"
    }
}

public struct GhostGuideStepPayload: Codable, Sendable, Equatable {
    public var stepID: String
    public var bbox: IPCRect
    public var instruction: String
    public var advanceOnClick: Bool

    public init(stepID: String, bbox: IPCRect, instruction: String, advanceOnClick: Bool = true) {
        self.stepID = stepID
        self.bbox = bbox
        self.instruction = instruction
        self.advanceOnClick = advanceOnClick
    }

    enum CodingKeys: String, CodingKey {
        case stepID = "step_id"
        case bbox, instruction
        case advanceOnClick = "advance_on_click"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        stepID = try c.decode(String.self, forKey: .stepID)
        bbox = try c.decode(IPCRect.self, forKey: .bbox)
        instruction = try c.decode(String.self, forKey: .instruction)
        advanceOnClick = try c.decodeIfPresent(Bool.self, forKey: .advanceOnClick) ?? true
    }
}

public struct CursorHaloStatePayload: Codable, Sendable, Equatable {
    public var state: HaloState

    public init(state: HaloState) {
        self.state = state
    }
}

public struct ObserveRequestPayload: Codable, Sendable, Equatable {
    public static let defaultInclude: [ObserveInclude] = [.axTree, .window, .crop]
    public static let defaultMaxDepth = 40
    public static let defaultMaxNodes = 1200

    public var include: [ObserveInclude]
    public var maxDepth: Int
    public var maxNodes: Int

    public init(include: [ObserveInclude] = ObserveRequestPayload.defaultInclude, maxDepth: Int = Self.defaultMaxDepth, maxNodes: Int = Self.defaultMaxNodes) {
        self.include = include
        self.maxDepth = maxDepth
        self.maxNodes = maxNodes
    }

    enum CodingKeys: String, CodingKey {
        case include
        case maxDepth = "max_depth"
        case maxNodes = "max_nodes"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        include = try c.decodeIfPresent([ObserveInclude].self, forKey: .include) ?? Self.defaultInclude
        maxDepth = max(1, try c.decodeIfPresent(Int.self, forKey: .maxDepth) ?? Self.defaultMaxDepth)
        maxNodes = max(1, try c.decodeIfPresent(Int.self, forKey: .maxNodes) ?? Self.defaultMaxNodes)
    }

    public var includeSet: Set<ObserveInclude> { Set(include) }
}

public struct ClearOverlayPayload: Codable, Sendable, Equatable {
    public var what: ClearTarget

    public init(what: ClearTarget = .all) {
        self.what = what
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        what = try c.decodeIfPresent(ClearTarget.self, forKey: .what) ?? .all
    }
}

public struct RecordControlPayload: Codable, Sendable, Equatable {
    public var command: RecordCommand

    public var askConsent: Bool?
    enum CodingKeys: String, CodingKey { case command; case askConsent = "ask_consent" }

    public init(command: RecordCommand, askConsent: Bool? = nil) {
        self.askConsent = askConsent
        self.command = command
    }
}

public struct RecordConsentPayload: Codable, Sendable, Equatable {
    public enum Reason: String, Codable, Sendable { case space, esc, timeout, headless, busy, unavailable }
    public let reason: Reason
    public let approved: Bool
    init(_ reason: Reason) {
        self.reason = reason
        self.approved = reason == .space
    }
}
