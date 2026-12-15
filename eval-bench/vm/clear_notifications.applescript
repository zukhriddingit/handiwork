-- Close notification alerts and banners by walking NotificationCenter's tree; `entire contents`
-- returns nothing on this macOS. Guest only.
on closeIn(el, depth)
	tell application "System Events"
		try
			repeat with a in actions of el
				if description of a is "Close" then
					perform a
					return 1
				end if
			end repeat
		end try
		if depth < 7 then
			try
				repeat with c in UI elements of el
					if my closeIn(c, depth + 1) is 1 then return 1
				end repeat
			end try
		end if
	end tell
	return 0
end closeIn
set closed to 0
repeat 20 times
	set found to 0
	tell application "System Events"
		try
			repeat with w in windows of process "NotificationCenter"
				if my closeIn(w, 0) is 1 then
					set found to 1
					exit repeat
				end if
			end repeat
		end try
	end tell
	if found is 0 then exit repeat
	set closed to closed + 1
	delay 0.4
end repeat
return closed
