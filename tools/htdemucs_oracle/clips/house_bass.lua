use_bpm(124)
live_loop("bass", function() track(0) use_synth("tb303")
  for i = 0, 7 do play(note(i < 4 and "a1" or "f1") + ((i % 4 == 3) and 12 or 0), {release = 0.25, cutoff = 85, res = 0.3, amp = 0.7}) sleep(0.5) end end)
