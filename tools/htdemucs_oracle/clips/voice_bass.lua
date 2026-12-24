use_bpm(90)
live_loop("b", function() track(0) use_synth("fm") play("a1", {release = 0.8, amp = 0.6}) sleep(1.5) play("e2", {release = 0.4, amp = 0.6}) sleep(0.5) play("g1", {release = 0.9, amp = 0.6}) sleep(2) end)
