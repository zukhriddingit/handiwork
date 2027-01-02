# Changelog

All notable changes to Handiwork. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [0.2.1] - 2027-01-01

### Fixed
- A click could open the wrong row when a list was sorted between your approval and the click, for example invoice INV-10420 instead of INV-1042. Handiwork now looks once more after approval, and again just before it presses. If it sees that the row moved, it does not click. If a web page answers slowly, it waits and looks again, and a click you approved with Space is not sent when the page cannot be checked in time. A click that did not need Space still goes ahead. A page that freezes for longer than this wait, and then sorts just as the click arrives, can still get past the check. After a stopped click, a replay finds the row by what it says and previews it again under the same approval rules, without a model call.
- A saved task that clicks a button every row has, such as "Open", now finds its row by the row's own words and not by its position. This also covers web pages that draw their rows with plain boxes, as long as the row can be told from the layout. If it cannot, the position is used as before. If no row or more than one row matches, the replay does not guess. It stops, or asks the model if repair is on.
- When a saved task runs with another search value, it takes the only result, the one the task names, or the first if the task says so. With several results and nothing to choose by, it no longer opens whichever is in the old position.
- Tasks saved before this version use the row that the task's own words name, such as "Open invoice INV-1042". If they name none, they keep using the position until they are learned again.

## [0.2.0] - 2026-12-18

### Added
- Quick Prompt has an experimental Live view for questions about one changing Mac window. Start a bounded session with an explicit model. Use **Plan task…** to end Live and review a separate command.
- **Talk** drafts editable text with optional on-device US English speech on supported macOS 26 systems built with Xcode 26 or newer.
- **Replay** finds saved tasks for the current app and previews a local run without model repair.

### Fixed
- A saved task for “Click the 7 button once” could be selected when you asked for 8. Automatic matching now checks the requested wording against the task after substituting its known parameters. Changing a fixed target or the order of steps requires a new plan. Some paraphrases will need an explicit selection in Replay.
- A local model can use a shorter answer for a request such as “Click the Export button once” when exactly one named button matches. The proposed control must match that button and still passes through the normal checks.

## [0.1.7] - 2026-12-15

### Fixed
- Shotcut replay now stops when a drag unexpectedly leaves a clip’s former position empty or a repair changes a clip on another track. These checks also cover recordings without saved clip ends and clips with matching edges on adjacent tracks. A playhead covering one sample no longer hides two clear readings of empty track. Handiwork checks after the drag and cannot undo it.
- Slow screenshot delivery can no longer count toward the full 0.8 seconds needed to confirm a drag result has settled.
- **Fast Replay** now shortens pointer movement only when the shorter preview also applies. The first automatic plan gets a 400 ms preview and a 120 ms approach. A follow-up automatic plan in the same app gets 100 ms and 48 ms only after the previous automatic plan fully succeeds. Interruptions, repairs, manual approvals and app switches restore the full timing. Headless runs ignore the setting.

## [0.1.6] - 2026-12-15

### Changed
- Finding a saved task by its name or a similar prompt now reuses a compiled schema to validate recordings without a page origin. Site-specific recordings and Python inputs retain the original validation. All paths still check step dependencies.

### Added
- Run `uv run python tools/bench_matching.py` in `agent-core` to measure matching against synthetic tasks. The benchmark checks that both paths return the same task, saved values and key.

## [0.1.5] - 2026-12-15

### Changed
- **Replay in This App…** now asks the local core for just the current app’s task summaries. Opening the menu no longer has to load the names and metadata of recordings in every other app. Selection still checks the app and recording again before showing the approval preview.
- `GET /api/skills` accepts an optional exact `bundle_id` filter. It works with `summary` and `skill_id`. Existing callers that omit it still receive results across apps.

### Fixed
- Replaying a saved task from Terminal could bring Shotcut’s windowless launcher forward and stop with `MISSING_AX_TREE`. The installed CLI now checks for a single editor window owner when a launcher and its child share the same application executable. Ambiguous matches stop before a run starts.

### Added
- Run `uv run python tools/bench_library.py` in `agent-core` to compare both lookup paths offline. It uses synthetic tasks in an in-memory database.

## [0.1.4] - 2026-12-15

### Changed
- The core skips unused model libraries at startup. With the model set to None, both cloud SDKs stay unloaded.
- Setup and an empty `handiwork replay` list now show how to teach a five-click Calculator task and replay it from the menu bar.

### Fixed
- Skipping the permission step or reaching its timeout now shows which permissions to finish before recording.

## [0.1.3] - 2026-12-15

### Added
- **Replay in This App…** lets you select a saved task for the frontmost app from Handiwork’s menu. It uses the saved values, disables model repair and waits for Space before acting.

### Fixed
- The “Skill ready” notice clears after two seconds or when the next plan opens. It no longer leaves the app looking busy after you stop recording.

## [0.1.2] - 2026-12-15

### Added
- Type `handiwork replay` in Terminal to choose a saved task by number. The picker uses recorded values, previews each plan for approval and disables model repair. Return cancels at the list. Esc cancels the preview.

### Changed
- Setup defaults to **None** on a new installation. Return keeps an existing model selection. Prompt learning and repair are still available with `handiwork model`.
- Listing saved tasks now fetches summaries. Looking up an ID requests only matching tasks. Existing clients can still request the full library.
- The CLI and MCP server can receive a completed result between progress polls. The default API request still returns immediately.

### Fixed
- Replay stops before starting a run if the target app cannot open. The picker also stops if a recording has been replaced during selection or exceeds the 50-step limit.

## [0.1.1] - 2026-12-15

### Fixed
- Handiwork can replay demonstrations in Calculator and TextEdit on macOS 26.6.2 when macOS cannot supply an optional button subrole or text area description. It still requires a separate label or identifier and stops on incomplete structural reads.
- Local replay no longer says it is asking a model while checking the saved steps. The CLI now suggests what to check if it cannot read the window or the recorded steps no longer match.
- Setup explains how to teach a task without a model. The [Calculator walkthrough](README.md#teach-it-by-showing) shows how to reuse the same actions on a different input.

This is a source-only alpha. The limitations of 0.1.0 still apply.

## [0.1.0] - 2026-12-15

The first public alpha of Handiwork, which began as the PHANTOM course project. Build it from source on an Apple silicon Mac running macOS 15 or later.

The repository first went public on 2026-12-11 as "Deftly" and was renamed to Handiwork the same day, before any release; GitHub redirects the old URLs. If you installed it under the old name, run `deftly uninstall --purge` and `uv tool uninstall deftly-core` first, then install Handiwork and replace the `deftly@deftly` plugin with `handiwork@handiwork`.

### Added
- **Drag support.** Plan, preview, record and replay a drag with modifiers. Repair either endpoint when the interface changes. The benchmark adds a local review board and a VM-only Shotcut timeline fade.
- **Fast Replay.** An optional menu setting shortens automatic follow-up previews for saved skills. Required Space approvals still apply.
- **Weekly Shotcut benchmark.** The VM runs an edit on three included clips and checks the exported videos. Replay checks trim and fade results before proceeding.
- **Learn, compile, replay, repair.** Handiwork learns a skill from a model run or a demonstration recorded from the menu bar or with `handiwork record`. A saved skill can replay locally. Model-assisted repair is available when a step fails.
- **Plugin for coding agents** (`plugins/handiwork`): an MCP server and a skill for Claude Code, Codex and any MCP client.
- **One-command install** from source (`./install.sh`), and the `handiwork` command: `setup`, `status`, `doctor`, `run`, `record`, `start`, `stop`, `restart`, `autopilot`, `sensitive`, `model`, `skills`, `memory`, `connect`, `logs`, `dashboard`, `uninstall`.
- **Works with no model.** Tasks you teach by showing replay with no model and no API key; Claude Haiku 5.5 is the default when you add one.
- **Brakes inside the Mac app:**
  - the plan is drawn before the pointer moves;
  - moving the mouse or pressing Esc aborts;
  - only a physical Space press approves a plan; a script's Space is ignored;
  - destructive steps wait for Space;
  - Autopilot is off by default, and only the user can turn it on;
  - sensitive apps always wait for Space, and you can add your own;
  - browser skills remember their site (a website or a page like `chrome://settings`), and wait for Space anywhere else; in a browser, a skill with no site always waits;
  - an agent must get your OK on the Mac before it can record you.
- **A locked-down local API:** a mandatory token in a private file, sent in a header only; loopback `Host` names only; browser origins refused.
- **Benchmark** (`eval-bench/`): 31 tasks in 12 apps and five drift types, three arms.

### Fixed
- Accessibility walks skip off-screen panels before reading their children to avoid a Shotcut crash. The VM benchmark also sets aside Shotcut’s crash history during a run and restores it on undo.

### Known limitations
- Teaching a new task can fail. In eight fresh Shotcut trials across development builds, three produced a verified skill. All nine subsequent replays passed. One needed a model call for repair.
- If a notification covers a target, Handiwork can stop before clicking. Interrupting a drag may leave a partial edit in the target app.

[0.2.1]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.2.1
[0.2.0]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.2.0
[0.1.7]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.1.7
[0.1.6]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.1.6
[0.1.5]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.1.5
[0.1.4]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.1.4
[0.1.3]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.1.3
[0.1.2]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.1.2
[0.1.1]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.1.1
[0.1.0]: https://github.com/zukhriddingit/handiwork/releases/tag/v0.1.0
