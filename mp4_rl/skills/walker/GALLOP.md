# SKU1 gallop

Five gallop policies for the Mini Pupper 4 (SKU1), packed for the robot's firmware and run on its board at 50 Hz. All
gallop on a 3.5 Hz stride clock: a policy trained to follow a reference stride fed forward under its corrections,
with the stride then merged into one 470-160-160-96-12 network for export. All were trained with the sensing-to-servo
delay drawn over 8-55 ms; the robot behaves as if it were about 40 ms.

| File | What it is | On the robot |
|---|---|---|
| `policies/sku1_gallop/gallop_sku1_fdb.mpxp` | The gallop on a stride derived from motion capture of galloping dogs; the abduction's departures from the stand charged | Ran 8 s at 0.45-0.5 m/s on glossy floor without falling, repeatedly; the board's filtered tilt about 10 deg median, 19 deg at the 90th percentile; settles with 2-4 s of stepping after a stop |
| `policies/sku1_gallop/gallop_sku1_n2.mpxp` | The same line on a designed stride (front feet landing further forward, the front hips allowed 76 deg from the stand), with a cost on drifting sideways off the held heading's line | Ran 8 s at 0.45 m/s; the lowest tilt of the runs (about 10 deg median, 18 deg at the 90th percentile) |
| `policies/sku1_gallop/gallop_sku1_y1.mpxp` | N2's parent: the motion-capture stride with the front feet shifted 40 mm forward and the front hips allowed 76 deg, so the front thighs reach past vertical | Ran 8 s at 0.45 m/s and short runs at 0.4; fewer slips and trips than FdB; shakes a little while standing |
| `policies/sku1_gallop/gallop_sku1_k3da.mpxp` | An earlier line, with a lighter pull on the abductions | The most fluid look at 0.5 m/s, and the quietest stop; skews (front legs to the left), heading wanders; one 8 s run at 0.5 m/s was stopped by the board's fall rule at 7.9 s when the rear-left knee crossed its rod link |
| `policies/sku1_gallop/gallop_sku1_fd.mpxp` | FdB before its abduction charge | Steady at 0.4 m/s for 10 s; skews; marches on the spot after a stop |
