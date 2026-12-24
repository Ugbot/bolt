use_bpm(90)
live_loop("pl", function() track(0) use_synth("pluck") play(scale("a3", "minor_pentatonic"):choose(), {release = 0.6, amp = 0.4}) sleep(0.5) end)
live_loop("pad", function() track(1) use_synth("hollow") play(chord("a2", "minor7"), {attack = 1, release = 4, amp = 0.3}) sleep(4) end)
