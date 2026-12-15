# How Handiwork works

Handiwork has three parts. Each talks to the next over localhost, and every message is defined once in [`shared/schemas/`](../shared/schemas/).

```
 Handiwork.app (macos-daemon/)  <--- WebSocket --->  core (agent-core/)  <--- REST --->  handiwork-mcp (plugins/handiwork/)
 Swift, menu bar                    127.0.0.1:18420  Python, FastAPI        token        stdio MCP server for
                                                                                         Claude Code, Codex, …
```

## The Mac app (`macos-daemon/`)

A menu-bar app with no Dock icon. It holds the two macOS permissions and every brake.

**It sees.** It reads the accessibility tree of the front window and the menu bar, captures the window and a close-up around the pointer with ScreenCaptureKit, and reads the page's origin in browsers. It captures only when the core asks.

**It shows.** It draws the plan (numbered targets, a path, a confirmation bar) in click-through panels that never take focus.

**It acts.** It uses `CGEvent` to click, double-click, right-click, hover, drag, type, press shortcuts and scroll. The pointer glides so you can follow it.

A hover glides to a point and stays there for 300 ms by default (100–2000 ms). It sends no button or key events. The next hybrid observation includes the close-up around the pointer. The planner can use it to locate a newly visible handle, then check the resulting amount after dragging.

The daemon reserves one second of the core's five-second timeout for delivery. It runs step safety probes off the main actor. After a normal click it waits 150 ms, gives the focus read 120 ms and the optional window hash 180 ms. Each step logs elapsed milliseconds by phase. A dash means that phase did not run. A separate timer can enqueue the timeout reply on the same socket generation even if the main actor stalls.

A drag has one step number, two reticles and a connecting path. The approved fields include both endpoints, modifier keys, dwell and travel time. After holding the grip for 80 ms by default, the actuator moves 12 points toward the drop and pauses for 50 ms. It uses the rest of the travel time (450 ms total by default) to ease to the endpoint in roughly 8 ms ticks. Shorter drags go straight to the drop and wait there. After 60 ms of settling, the actuator checks the destination again on a separate queue while polling for takeover. An unreadable, changed or unauthorized drop cancels the gesture. Dwell is bounded to 0–1000 ms and travel to 100–3000 ms. A dwell over 200 ms limits travel to 2200 ms. Before pressing, the daemon checks that the remaining four-second budget covers the entire gesture, final check and settling. During the gesture the actuator checks the physical input latch, Esc and cursor drift locally. On cancellation it sends Escape, releases at the grip and clears the modifiers. Apps may already have applied changes while the pointer moved.

For a typing step, the actuator reads the current keyboard layout once on the main thread. It uses the system's single-key translations with Shift, Option or both and posts each matching key with its Unicode text. Real modifier presses and releases keep the session's modifier state consistent with the key flags. Unmapped characters and dead-key sequences use Unicode chunks. Each checked group of up to 16 UTF-16 units retains one 8 ms delay, so 1,024 ordinary characters have 512 ms of scheduled delay plus focus reads and event posting. The actuator checks takeover at each key, rechecks focus and caret at each group, and judges every Return separately. The four-second step deadline still applies.

Ghost Guide highlights the grip and names the destination or gives its global coordinates. It advances on the press inside the grip. It does not verify the user's release.

**It brakes, without waiting for the core:**
- A listen-only event tap aborts a running plan when you move the mouse more than 18 points or press Esc.
- A step marked destructive, or any plan in a sensitive app, waits for a real Space press on that plan.
- Autopilot is a setting of the app (`autopilotAllowed`), off by default. A request can ask for it but cannot turn it on.
- Before each press, the app checks what is under the pointer again. It refuses if a different control is there, or if it is a password field.

**It records.** In Watch-Once mode it captures clicks, drags and keys. A left press that travels more than six points before release becomes one drag with accessibility context and image crops at both ends. Shorter movements stay clicks. Watch-Once ignores passive pauses because it cannot distinguish an intentional hover from idle time. It never keeps characters typed near a password field.

All the testable logic lives in `HandiworkKit`. `HandiworkDaemon` is a thin AppKit shell.

## The core (`agent-core/`)

**Plans with a model.** For a new task it sends the model:
- the pruned accessibility tree, as a numbered list of controls;
- the window screenshot with those numbers drawn on it;
- the close-up.

The model answers with a control number, or a point for canvases. Each step is labeled safe, caution or destructive.

**Reads rulers.** For hybrid planning and repair, the core fits a straight line to visible accessibility labels in the current window. A row or column needs at least two monotone values with matching units and alignment within 2 points. The maximum fit error is the smaller of 1.5 points and 8% of the smallest tick spacing. Two labels alone cannot test linearity. The core looks for thin light or dark ticks up to 6 points before each label and uses consistent tick padding for obscured ticks. With fewer than two visible ticks it flags lower confidence. Label edges alone can be off by several points.

The planner gets the signed formula in full-window fractions. An absolute position uses the origin and scale. A duration uses the scale and the actual grip or boundary. A tooltip or duration field gives a possible extent from zero only when the durations agree. Frame timecodes use the known frame rate. Without one, the core flags common frame offsets or reports frames within a single second and omits fits that require guessing the rate. Hover marks and drag landings include nearby ruler readings. These readings leave the pixel correction threshold, replay verification and saved skills unchanged.

On the Shotcut `rp-hover` probe, the fit is 31.59 points per second. Compared with the independent 2× PNG, the errors at 0, 4 and 8 seconds are 0.72, 0.13 and 0.02 points. At that zoom, one point is about 32 ms and a 70 ms tolerance allows about 2.2 points. These errors measure agreement with the drawing. An app can truncate labels and draw a four-second tick some distance beyond the true four-second position.

**Anchors timeline positions.** When time zero is visible, the core pairs it with a thin vertical line that crosses the ruler and continues into the track without a matching accessibility control. A dark divider at a hidden zero tick gives the track-facing boundary. Each observation stands alone. The core prefers an enabled timecode field labeled as the current position, including a label on its spin box. Otherwise it requires a unique plausible pairing of a sub-second field and a line. The span must be at least 24 points and agree with the label scale to within 12%. Missing or ambiguous evidence leaves the label fit in place. A difference over 1% marks the drawn labels as approximate in the prompt.

In the weekly probes, the lines at 4.000 s and 2.500 s give 30.00 and 30.08 points per second respectively, compared with 31.5 from the labels. For a precise trim, the planner can set and verify the playhead and aim at its measured line. Grip inset, snapping, ignored travel, frame rounding and extrapolation can still add error.

**Compiles skills.** A successful run or a recording becomes a skill (`shared/schemas/skill.schema.json`). It is a list of steps, each with:
- an accessibility selector (role, identifier, name, ancestors, index);
- a perceptual hash of the target's surroundings;
- its position relative to the window;
- a postcondition (what should appear afterwards).

Typed text that looks like a value becomes a parameter.

The compiler keeps a hover before a nearby pointer action or a newly revealed control. Replay previews the hover first, then matches the next target against a fresh observation. A repeated drag replaces its predecessor only when the first drag showed no change. For example, Chrome exposes the board card as a button that disappears from Editing after a successful drop. A changed cursor crop alone says nothing about whether the card moved.

A drag resolves both endpoints in the same observation and checks them against the displays reported by the daemon. A drop outside the focused window needs another visible window in the observed tree. The daemon checks that the targets belong to the intended app. A distinct named drop control gets its own selector, image hash when available and window position. Otherwise the skill stores a displacement from the resolved grip, useful for sliders and trim handles. Off-center grips and named drops keep their offsets from the live control centers. Both must remain inside their respective controls. After approval the core checks fresh accessibility and image evidence at both endpoints. Neither endpoint can grant privacy consent. A repair requests both ends and saves the new pair after the step passes its checks. Drops onto Trash, Bin and delete controls require Space.

**Replays and repairs.** On replay each step is resolved with no model call:
1. by selector;
2. else by image hash near where it should be;
3. else by stored position.

If none works, or the postcondition fails, one model call repairs that step: it relocates the target or dismisses a dialog that got in the way. The fix is saved into the skill.

**Remembers.** Per-app notes ("episodes" and "habits") in SQLite are fed back into prompts. The store is capped, and you clear it with `handiwork memory clear`.

**Serves.**
- The WebSocket for the app.
- The REST API (`shared/schemas/run.schema.json`) for the MCP server, the CLI and the benchmark.
- A debug dashboard.

Every request needs the private token, and only loopback `Host` names are accepted.

**Routes models.** Anthropic, OpenAI, a local OpenAI-compatible server, or none (replay only). Every call has a timeout and reports tokens, cost and latency.

## The MCP server (`plugins/handiwork/`)

A small stdio server that only calls the core's REST API. Its tools:
- `status`;
- `list_skills`;
- `run_task`, which starts a run and polls it;
- `abort_run`;
- `start_recording` / `stop_recording`;
- `observe`, a filtered summary of the front window;
- `open_app`.

The `handiwork` skill tells the agent when Handiwork is the right tool, and how to relay a "press Space" to you. Tools that act are marked as such, so clients that ask before acting will ask.

## Coordinates

Everything that crosses a boundary is in global top-left points: the CoreGraphics and accessibility space, where a display to the left of the main one has negative x. Images carry their own frames, so pixels map back to points. Only `CoordinateMapper.swift` converts to AppKit's bottom-left space.

## Files on your Mac

| Path | What |
|---|---|
| `~/Applications/Handiwork.app` | the app |
| `~/.config/handiwork/` | `token`, `core.env` (model and keys), `source` (your checkout) |
| `~/Library/Application Support/Handiwork/handiwork.db` | skills, memory, run history |
| `~/Library/Logs/Handiwork/` | `core.log`, `app.log` |
| `~/Library/LaunchAgents/<bundle id>.core.plist` | keeps the core running |
| `~/Library/LaunchAgents/<bundle id>.app.plist` | opens the app at login, if you chose that |
