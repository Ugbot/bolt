use_bpm(124)
live_loop("chords", function() track(0) use_synth("supersaw")
  play(chord("a3", "minor7"), {release = 1.5, amp = 0.25, cutoff = 95}) sleep(2)
  play(chord("f3", "major7"), {release = 1.5, amp = 0.25, cutoff = 95}) sleep(2) end)
