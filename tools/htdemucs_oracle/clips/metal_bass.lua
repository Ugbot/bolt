use_bpm(110)
live_loop("b", function() track(0) use_synth("saw") play("c2", {release = 0.4, amp = 0.5, cutoff = 64}) sleep(0.5) play("c2", {release = 0.3, amp = 0.5, cutoff = 64}) sleep(1) play("eb2", {release = 0.4, amp = 0.5, cutoff = 64}) sleep(0.5) end)
