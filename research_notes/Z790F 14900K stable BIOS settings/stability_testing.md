# Stability testing procedure for DDR5 + i9-14900K (ROG STRIX Z790-F, 2 x 24 GB Hynix M-die class, RTX 3090 under the DIMMs)

Research date: 2026-12-19.

Source access, which limits how far these notes can be trusted:

- **Opened and read in full:** MemTestHelper OC guide (GitHub), PassMark MemTest86 troubleshooting and execution-time pages, ASUS ROG memtest article, testmem5.com, the Hardwareluxx memory-test overview thread, the y-cruncher version history, Intel support article 000102331, and the RAD Game Tools Oodle/Intel page.
- **Blocked (HTTP 402/403/404 or empty page):** overclock.net, TechPowerUp, Igor's Lab, the ROG forum, the Karhu site, and the y-cruncher stress-test guide. Claims from these come from search-result snippets only and are marked "(snippet)". Treat them as leads to verify, not confirmed readings.
- **Not reached at all:** Buildzoid / Actually Hardcore Overclocking, SkatterBencher, Hardware Unboxed, and the r/overclocking wiki.

## 1. Which memory stress tests are most effective for DDR5 on Raptor Lake, what does each catch, and which are free?

### Takeaway
No single tool is sufficient. The community pattern is one bootable test (MemTest86) to find defective hardware, one or two Windows RAM testers (TestMem5 and/or Karhu) for DRAM timing and voltage errors, and y-cruncher (FFTv4 / N63 / VT3) because it is the most sensitive to the CPU's memory controller. All are free except Karhu (about EUR 10) and OCCT beyond one hour per run. Note that the "VST" test named in older guides no longer exists in current y-cruncher builds.

### Cited Findings
- **MemTest86 (PassMark):** free and commercial editions; supports DDR5, XMP, UEFI and ECC; "13 different RAM testing algorithms". — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **MemTest86 scope:** it "cannot diagnose many types of PC failures", and "not all errors reported by MemTest86 are due to bad memory" because it also exercises the CPU, caches and motherboard. — [PassMark troubleshooting](https://www.memtest86.com/troubleshooting.htm)
- **Bootable vs. Windows testers:** bootable tools cover all memory without OS interference and suit finding defective RAM. Windows tools (HCI, Karhu) suit overclock stability, where a failure points to the whole chain of CPU, caches, memory controller and RAM. This is one forum member's framing. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **TestMem5 (TM5):** free, no installer. Latest version is 0.13.1 (2024-07-09), written by Serj and maintained by CoolCmd. It needs Administrator rights and an enabled page file. It tests only free memory (example: 30,208 MB tested of 32,694 MB). — [testmem5.com](https://testmem5.com/)
- **TM5 0.13.1 bundled configs:** — [testmem5.com](https://testmem5.com/)
  - Universal 2 @LMHz: the default.
  - Super Light 2 @anta777: "good for preliminary testing".
  - Extreme @anta777: "for final testing".
  - Absolut @anta777: a harder final check.
  - Heavy @anta777.
  - 1usmus v3: "for diagnosing errors", 17 tests per cycle.
  - DDR5 Intel @anta777: "primarily useful for DDR5 owners", 32 tests per cycle, 1-16 MB blocks.
  - DDR5 Ryzen3D @anta777.
  - Default @serj: "does not test very well, so it is not recommended".
- **TM5 standing:** the MemTestHelper guide calls TM5 with anta777 Extreme "the fastest and most stressful by quite a margin". Its author also once passed 30 minutes of TM5 and failed within 10 minutes of Karhu ("YMMV"). — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **Karhu RAM Test:** commercial, about EUR 10 per the forum. Supports up to 8 TB and 64 threads, has AVX/AVX2 code paths and runs from USB. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **Karhu price, other sources (snippets, conflicting):** EUR 9.99 in a February 2024 blog post — [unikoshardware](https://unikoshardware.com/2024/02/karhu-ram-test-v2-update-soon.html); "$10 ... up to 5 computers" in a forum post — [HardForum](https://www.hardforum.com/threads/whos-using-karhu-ram-test-software.2033723/).
- **y-cruncher:** freeware. The tests recommended for memory are FFTv4, N63 and VT3. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **y-cruncher test history:** — [y-cruncher version history](https://numberworld.org/y-cruncher/version_history.html)
  - VT3 was added in v0.8.1 (July 2023) as "a new implementation of the VST algorithm".
  - The VST algorithm was removed in v0.8.3 (December 2023).
  - v0.8.5 (July 2024) added FFTv4/SFTv4 and SNT/SVT ("small in-cache versions of N63 and VT3").
  - v0.8.6 (January 2025) removed the old FFT variants.
  - The latest listed version is v0.8.7.9547 (2025-11-23).
  - The author writes: "The overclocking community has shown VT3 to be the stronger stress test."
- **y-cruncher and the memory controller (snippets from the overclock.net Intel DDR5 thread; pages not opened):** — [overclock.net Intel DDR5 24/7 stability thread](https://www.overclock.net/threads/official-intel-ddr5-oc-and-24-7-daily-memory-stability-thread.1794772/page-1163)
  - "y-cruncher tests if IMC is correctly powered."
  - "Karhu can run at 8400+ without issue but VST/VT3 can't even do 1-2 cycles because the memory controller is unstable."
  - "y-cruncher is more controller sensitive."
- **OCCT:** the free "Personal" edition is limited to 1 hour of testing. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **OCCT memory test:** — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
  - Use the dedicated memory test with SSE and with AVX, 30 minutes each.
  - On Intel, "SSE seems better for testing IMC voltages, and AVX seems better for DRAM voltage".
  - The Large AVX2 CPU test stresses CPU and RAM together. Use Normal mode, because Extreme uses less RAM.
- **OCCT v17 (snippet):** the memory test was redesigned around 16 modular blocks. It runs under the OS and cannot test OS-reserved memory. — [TechSpot](https://www.techspot.com/news/112972-occt-17-introduces-redesigned-modular-memory-test.html)
- **Prime95 Large FFTs:** use a custom FFT range (e.g. 800K-800K), leave "Run FFTs in place" unchecked and set `TortureAlternateInPlace=0`, because in-place testing uses little RAM. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **HCI MemTest:** freeware and commercial. The MemTestHelper GUI has been end-of-life since 11/2019. In one user's run on 32 GB, HCI took about 13 hours for 1000% while Karhu took about 4.5 hours for 7000%. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **Linpack Xtreme:** freeware; "tends to crash unstable PCs in a shorter period of time". Forum members disagree about whether LinX-type tests suit memory testing. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **Not recommended:** the AIDA64 memory test and MemTest64 are "not very good at finding memory errors". — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **Windows Memory Diagnostic (mdsched.exe)** is listed as built in, with no quality claim. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)

### Inferences
- Guides that say "y-cruncher VST + VT3" assume y-cruncher v0.8.2 or older. On a current download (v0.8.5 or later) the equivalent memory-heavy selection is FFTv4 + N63 + VT3. The owner should either use those or deliberately fetch an old build, and should not expect to find "VST" in the menu.
- Free toolkit that covers everything: MemTest86 (bootable), TestMem5 0.13.1, y-cruncher, Prime95, and OCCT Personal in 1-hour blocks. Karhu is the only paid item and is optional.
- The MemTestHelper guide is written for DDR4 but is still the most-cited written reference. Its tool ranking carries over; its voltage names do not.

### Gaps
- No official ASUS documentation was found on the MemTest86 build launchable from the ROG UEFI (version, feature limits against the USB edition).
- The y-cruncher author's own description of what each component test stresses was not retrieved (guide page returned 404). The "VT3/VST stress the memory controller" claims are community-sourced only. The task's "VT3 may fail stock machines" claim appears only as a second-hand forum snippet, not in the changelog.
- Karhu's own site could not be read, so its current price and feature list are unconfirmed first-hand.
- Whether OCCT's current free tier is still limited to 1 hour, and how it reports WHEA errors, was not confirmed from OCBASE's own pages.

## 2. Accepted pass criteria per test, and a sensible ordered plan for 48 GB

### Takeaway
Community pass marks are: zero errors in every test; MemTest86 default 4 passes; TM5 anta777 Extreme 3 cycles (Absolut overnight for extra margin); Karhu at least 5000-6400%; and y-cruncher FFTv4 / N63 / VT3 for about 100 minutes. One error anywhere is a fail. For 48 GB the full sequence takes on the order of a day of machine time, best split over two nights.

### Cited Findings
- **MemTest86 passes:** "Generally a single pass is sufficient to catch consistent errors". The default is four passes and the first is shorter. "For complete confidence, when intermittent errors are suspected, testing for a longer period is advised". Most field faults are intermittent and linked to temperature, EMI, timings or voltages. — [PassMark execution time](https://www.memtest86.com/tech_execution-time.html)
- **PassMark, quoted by a forum member:** "If you are pressed for time, do a single pass of the test. If you have more time, do 2 to 4 passes." Another member considers 7 passes practical. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **ASUS (about Memtest86+):** "Two cycles is the bare minimum in my view"; "Only a flawless or error free cycle is acceptable"; a clean run is "most likely" stable but never a 100% guarantee. — [ASUS ROG memtest guide](https://rog.asus.com/articles/guides/memtest-user-guide-for-rog-motherboards/)
- **"All valid memory errors should be corrected."** Running marginal memory risks data loss or disk corruption. — [PassMark troubleshooting](https://www.memtest86.com/troubleshooting.htm)
- **TM5 anta777 Extreme:** run 3 cycles, about 1.5-2 hours on 16 GB. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **TM5 guidance collected on the TM5 site:** — [testmem5.com](https://testmem5.com/)
  - 32 GB takes about twice the time of 16 GB (Veii).
  - Minimum 45-60 minutes for any validation "so the memory reaches thermal equilibrium" (Veii).
  - 1usmus v3 for diagnostics: 20-25 cycles ("takes like 3 hours").
  - Absolut: overnight.
  - One 2025 AM5 recommendation: 25+ cycles of 1usmus v3 or the DDR5 config, then 3+ cycles of Absolut or Extreme, "two or three configs at 4-8 h each".
  - One error is a fail. TM5 stops at the first error by default.
  - There is no "stop after N cycles" option. Watch the Cycle counter or set a minimum time.
- **Karhu:** minimum 5000%. Enabling CPU cache makes testing about 20% faster. Karhu's FAQ, as quoted by the guide, reports 99.41% error detection at 6400% coverage and 98.43% at 1 hour. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **Karhu detection rate at 1 minute or less (snippet):** 47.42%, from a table said to be based on more than 100,000 test runs. — [unikoshardware](https://unikoshardware.com/2024/02/karhu-ram-test-v2-update-soon.html)
- **HCI MemTest:** minimum 20% per thread per MemTestHelper (a quick check) — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md). A forum member says at least 800% with all threads for a "relatively safe" overclock — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/). These figures conflict; the second is the conservative one.
- **y-cruncher command from the overview thread:** `y-cruncher.exe skip-warnings pause:-2 stress -D:600 -TL:6000 FFTv4 N63 VT3`. The thread does not explain the parameters. — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **y-cruncher in the MemTestHelper guide:** no duration is given. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **OCCT memory:** 30 minutes SSE plus 30 minutes AVX. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **Passing one tool does not guarantee passing another (snippet):** memory can pass TM5 or Karhu at 1000%+ and still fail a y-cruncher benchmark. — [TechPowerUp forum post](https://www.techpowerup.com/forums/goto/post?id=4935957)

### Inferences
- **Reading the y-cruncher command:** `-D:600 -TL:6000` reads as 600 seconds per test and a 6000-second (100-minute) total. That matches the commonly quoted "1-2 hours of y-cruncher" criterion. This is an interpretation of the flags, not something the source states.
- **TM5 runtime at 48 GB:** scaling the 16 GB figure (1.5-2 hours for 3 cycles of Extreme) linearly gives roughly 4.5-6 hours. The actual time should be measured from the first cycle.
- **Conservative ordered plan for this build** (my synthesis of the sources above, not a published procedure). Stop at the first error, fix, and restart from step 2.
  1. **Baseline, about 1-2 hours.** XMP off (JEDEC defaults), BIOS defaults, MemTest86 from the BIOS or USB, default 4 passes, both sticks installed. Pass = 0 errors. This proves the hardware is healthy before any tuning. If it fails, go to stick isolation (question 4).
  2. **Smoke test at the target setting, about 15-20 minutes.** Either y-cruncher FFTv4 + N63 + VT3 for one loop each, or TM5 "DDR5 Intel @anta777" for 1 cycle. Pass = no error, crash or freeze. Catches gross memory-controller or voltage problems quickly.
  3. **Bootable check at the target setting, about 1.5-3 hours.** MemTest86, 4 passes. Pass = 0 errors, including Test 13 (row hammer).
  4. **Memory-controller test, about 100-120 minutes.** y-cruncher FFTv4 + N63 + VT3 looping. Pass = no error printed and no crash.
  5. **DRAM test, about 4.5-6 hours (overnight).** TM5 anta777 Extreme, 3 cycles. Pass = 0 errors. For extra margin, run Absolut 3 cycles on a second night.
  6. **Second-opinion test, optional and paid.** Karhu to at least 6400%; 10,000%+ if left overnight. Pass = 0 errors. If Karhu is skipped, substitute OCCT memory (30 minutes SSE, 30 minutes AVX) plus Prime95 Large FFTs with in-place disabled.
  7. **Heat-soak repeat.** Repeat step 4 or 5 with the GPU loaded (see question 6). This matters most here because the 3090 sits directly under the DIMMs.
  8. **Whole-system checks** (see question 8).
- For an "extremely stable" target, add margin rather than only passing at the edge. After a pass, confirm the system still passes with a little less cooling, or keep one speed step below the highest setting that passes. Thermal and aging drift are the stated causes of intermittent field errors.

### Gaps
- The overclock.net "Official Intel DDR5 OC and 24/7 daily Memory Stability Thread" first-post rules could not be read (paywall). Its exact listing criteria are therefore unverified here.
- No measured data was found for how long Karhu takes to reach 6400% or 10,000% on a 48 GB 14900K system.
- Buildzoid's and SkatterBencher's own stated pass criteria were not retrieved.

## 3. Interpreting failures: DRAM vs. memory controller (SA / TX VDDQ) vs. CPU core

### Takeaway
No tool names the faulty part. Diagnosis rests on which test fails, when it fails, and whether the failure follows a stick, a temperature or a CPU setting. The community rules of thumb:

- **Fast y-cruncher VT3 failures while TM5/Karhu pass:** memory controller (CPU SA, CPU VDDQ / TX VDDQ).
- **TM5/Karhu errors:** DRAM voltage or timings.
- **Errors only after 30-60+ minutes or with the GPU hot:** heat.
- **Errors or crashes in small in-cache CPU tests at any memory speed:** the CPU core.

All of these are community heuristics, not vendor documentation.

### Cited Findings
- **MemTest86 cannot determine the cause by itself.** Most failures are a module; otherwise "the only option is to replace parts until the failure is corrected". Components can be marginal together rather than individually defective, and "sometimes more conservative memory timings on the motherboard will correct these errors". — [PassMark troubleshooting](https://www.memtest86.com/troubleshooting.htm)
- **Valid vs. invalid MemTest86 errors:** a few failing addresses with one or two bits in error are likely valid. Many consecutive bad addresses with many bits in error can be a memory-size detection problem. "Intermittent errors are without exception valid." — [PassMark troubleshooting](https://www.memtest86.com/troubleshooting.htm)
- **MemTest86 Test 13 (row hammer):** errors "are most certainly real errors" but appear only under extreme access patterns. A warning rather than an error is shown if they occur only in the first, maximum-rate pass. Options are to accept the risk, replace the modules, or use ECC. — [PassMark troubleshooting](https://www.memtest86.com/troubleshooting.htm)
- **ASUS:** which individual test failed does not identify the cause. Any failure means the memory has not passed. Errors come from BIOS settings (timings, insufficient voltage) or a damaged DIMM. If errors persist after testing each module and slot, suspect compatibility or possible CPU damage. — [ASUS ROG memtest guide](https://rog.asus.com/articles/guides/memtest-user-guide-for-rog-motherboards/)
- **TM5 developer's position:** "The test number with the error means nothing." — [testmem5.com](https://testmem5.com/)
- **TM5 community decoder:** Veii's "TM5 Errors Decyphered" applies to the 1usmus v3 config only, not to anta777 configs. — [testmem5.com](https://testmem5.com/)
  - Error 0: most often too little DRAM voltage. On DDR5, "a run of #0 errors (maybe with #15): raise VPP".
  - Error 6: the memory controller (on Intel, VCCSA or VCCIO).
  - Errors 7 and 11: tend to appear only after a while. #11 is "often RAM overheating".
  - Error 13: often overheating, too much voltage, or poor signal from the termination (RTT) settings.
  - Error 15: can also be an unstable CPU core.
- **Unverified Scribd copy of a 1usmus error guide (snippet):** errors 5 and 6 point to a timing mismatch between DIMMs; error 7 usually means too little DRAM voltage; a single isolated error can indicate too-low VCCSA. — [Scribd: 1usmus error diagnosis](https://www.scribd.com/document/757405732/1usmus-Error-Diagnosis)
- **Not every red TM5 message is a RAM error.** "Failed to allocate memory for testing" is not a memory failure, and error -52047 can be a program or page-file problem (the developer notes it can also be low memory voltage). "Error in test N" and "One of the testing threads has been crashed" do point to memory. — [testmem5.com](https://testmem5.com/)
- **Fix routine after an error:** undo the last change; check memory temperature; drop frequency or adjust voltage in small steps (25-50 mV for SA-type rails, since too much can make it worse); rule out an unstable CPU overclock; then retest with another tool. — [testmem5.com](https://testmem5.com/)
- **y-cruncher failures and controller voltages (snippets from the overclock.net thread; pages not opened):** — [overclock.net Intel DDR5 24/7 stability thread](https://www.overclock.net/threads/official-intel-ddr5-oc-and-24-7-daily-memory-stability-thread.1794772/page-1294)
  - "Probably you need to adjust your SA or VDDQ TX voltage."
  - "Start with TX from 1.25 V and run VST. When VST fails increase TX in steps of 10 mV."
  - Adjust SA in 5 mV increments.
- **One Raptor Lake report (snippet):** 1 error after 1 hour with auto-set SA 1.35 V and VDDQ 1.5 V. This illustrates that Auto voltages can be far from optimal. — [overclock.net Raptor Lake IMC discussion](https://www.overclock.net/threads/raptor-lake-13th-gen-ddr5-ddr4-imc-discussion.1801474/page-26)
- **y-cruncher soft errors:** since v0.7.5 they show the logical core number, "which helps find weak cores". Since v0.8.6 the stress tester shows elapsed time when an error occurs. — [y-cruncher version history](https://numberworld.org/y-cruncher/version_history.html)
- **CPU overclock and memory errors:** disable the CPU overclock while tuning RAM, because an unstable CPU can cause memory errors. Any crash, freeze, BSOD or error means frequency is too high or settings are wrong. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **WHEA-Logger Event 19 (snippets, weak sourcing):** a corrected hardware error, usually reported against the processor core with type "Cache Hierarchy Error"; the CPU corrected it internally — [Intel Community](https://community.intel.com/t5/Processors/Core-i5-7400T-Cache-Hierarchy-Error-WHEA-Logger-Event-ID-19/m-p/1400306). In some cases replacing the CPU stopped the errors — [Intel Community](https://community.intel.com/t5/Processors/i7-6700K-Flood-of-Cache-Hierarchy-Error-Event-19-Need-help/td-p/299285).

### Inferences
- **Practical decision table for this build** (synthesis; each row is a heuristic):

  | Observation | Most likely cause |
  |---|---|
  | Fails MemTest86 at JEDEC / XMP off, and the error follows one stick | Defective DIMM: RMA |
  | Fails at JEDEC on both sticks individually, in the same slot | Slot, board or CPU, not the sticks |
  | y-cruncher VT3 / N63 fails within minutes while TM5 / Karhu run clean for an hour | Memory controller rails (CPU SA, CPU VDDQ / TX VDDQ) or frequency too high for this CPU's controller |
  | TM5 / Karhu errors at a steady rate from the start | DRAM VDD/VDDQ too low or timings too tight |
  | Errors appear only after 30-60+ minutes, or only with the GPU loaded, and vanish with a fan on the DIMMs | Heat |
  | In-cache CPU tests fail, or WHEA "internal parity" / "cache hierarchy" events appear even with memory at JEDEC | CPU core voltage or a degraded CPU, not memory |

- A WHEA processor-core event during a memory test should not be read as proof the sticks are bad. Rerun the same test at JEDEC memory settings. If WHEA events continue, the CPU side is the suspect.
- The error-number decoding is defined only for the 1usmus v3 config. To attempt number-based diagnosis, run 1usmus v3 for that purpose and use Extreme / Absolut purely as pass/fail.

### Gaps
- No authoritative (Intel, ASUS or Microsoft) source was found that maps specific WHEA error types to core voltage vs. memory on Raptor Lake. The association of WHEA parity or cache-hierarchy errors with core instability is community lore that could not be cited.
- No source was found that maps anta777 Extreme / Absolut error numbers to causes; the developer says the numbers mean nothing.
- Safe daily ranges for CPU SA, CPU VDDQ / TX VDDQ and DRAM VDD/VDDQ were out of scope for this note and not verified here.

## 4. Isolating a bad stick: single-DIMM testing, slot choice, JEDEC speeds, and when to RMA

### Takeaway
Test at BIOS defaults (XMP off) first, one stick at a time in the same slot (A2 on ASUS four-slot boards), using MemTest86. A stick that errors at default settings in a slot where the other stick passes is defective and should be returned. Errors that appear only at XMP 7200 are not grounds to call a stick defective by themselves, though a kit that cannot pass its own rated XMP is commonly returned.

### Cited Findings
- **ASUS isolation steps:** reset to BIOS defaults (F5), then test each module alone in the first DIMM slot. A module that consistently errors while another does not is defective. Keep the same slot to rule out a bad slot. Once modules pass at defaults, add the second module in the same-coloured slot. — [ASUS ROG memtest guide](https://rog.asus.com/articles/guides/memtest-user-guide-for-rog-motherboards/)
- **ASUS slot guidance (snippet; the FAQ's example board is a Z690):** one module goes in DIMM_A2; two modules go in A2 and B2. The user manual's "Recommended memory configuration" section is the per-board authority. — [ASUS FAQ 1047257](https://www.asus.com/support/FAQ/1047257)
- **PassMark isolation methods:** removing modules "is simplest method for isolating a failing modules"; record exactly which modules are installed for each pass or fail. Rotating modules needs three or more modules. Selective replacement is the last resort. Errors that appear only with several modules installed may come from mismatched or incompatible modules. — [PassMark troubleshooting](https://www.memtest86.com/troubleshooting.htm)
- **An error at default settings usually means the RAM is faulty** (one forum member's rule). — [Hardwareluxx overview thread](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)
- **Informal pass counts for single-stick tests (snippets):** 4 or more passes per stick, with some errors not seen until 8 or more — [Tom's Hardware forum](https://forums.tomshardware.com/threads/how-to-test-your-ram.3691373). Test every stick in every slot — [Ten Forums tutorial](https://www.tenforums.com/threads/memtest86-test-ram.14201/post-1537794).
- **Corsair SPD warning (snippet; the article covers DDR4):** if iCUE reports "Warning: DRAM Issue", it tries to repair the SPD automatically. If the warning persists, contact support for a replacement. — [Corsair: DRAM issue warning in iCUE](https://www.corsair.com/explorer/diy-builder/memory/what-should-i-do-if-i-get-a-warning-dram-issue-in-icue/)

### Inferences
- **Isolation matrix for a two-stick kit, 4 MemTest86 passes each:**
  1. Stick 1 in A2 at defaults.
  2. Stick 2 in A2 at defaults.
  3. If both pass, repeat each at XMP in A2.
  4. If one stick fails where the other passes, the stick is bad.
  5. If both fail in A2 at defaults, try B2. Failure there too points at the board or CPU.
- Memory errors have been seen on this board across two CPUs and two speeds (7200 and 6400). That history makes the JEDEC single-stick test the highest-value first step. It separates "a stick is defective" from "this board, CPU and cooling cannot hold that speed".
- The ASUS article says "first DIMM slot" while the ASUS FAQ says A2. The article is older and generic. A2 is the correct single-stick slot unless the Z790-F manual says otherwise.

### Gaps
- The ROG STRIX Z790-F GAMING WIFI manual's memory configuration page was not opened. A2 for one stick and A2/B2 for two is taken from the generic ASUS FAQ.
- Corsair's RMA policy wording for kits that fail at XMP but pass at JEDEC was not found.

## 5. DDR5 temperature: how hot, when errors start, how to monitor, GPU influence, mitigations

### Takeaway
There is no vendor-published "error threshold". Forum and reviewer reports cluster around overclocked DDR5 (Hynix included) starting to error once the SPD hub sensor passes roughly 50-55 C, and lower when a profile is on the edge. This is far below the roughly 85-95 C the chips are rated for, and the hub sensor can read 10 C or more below the hottest spot. The consensus mitigation is direct airflow over the DIMMs. No measured data was found on how much an RTX 3090 specifically raises DIMM temperature.

### Cited Findings
- **Ideal range:** RAM is temperature sensitive, ideally about 30-40 C, though some ICs tolerate more. Hot RAM may need looser tRFC. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **Late TM5 errors often point to heat.** Validation runs should last at least 45-60 minutes so the memory reaches thermal equilibrium. — [testmem5.com](https://testmem5.com/)
- **Forum rule of thumb, single user (snippet):** "above 50 C random issues are likely to occur ... Above 55 C, crashes are likely to occur". — [overclock.net: DDR5 and cooling](https://www.overclock.net/threads/ddr5-and-cooling.1797771/page-2)
- **Owner report (snippet):** errors in OCCT and TestMem5 started "right at 52 C and up" and stopped once fans kept the sticks below 52 C. — [ROG forum: G.Skill DDR5-6000 temperatures](https://rog-forum.asus.com/t5/intel-700-600-series/g-skill-ddr5-6000-mhz-cl-36-z690-extreme-temperatures/td-p/900381)
- **Owner report (snippet):** a Hynix-based G.Skill kit reached 55 C+ in heavy use and 70 C+ in stress testing. — [overclockers.com forum](https://www.overclockers.com/forums/threads/is-55-degrees-hot-for-32gb-ddr5-6000mhz-1-35v.807511/)
- **ASUS forum moderator (snippet):** 63 C "is well within stock operating range, however, when overclocking it can become a problem". — [ROG forum: memory temps too high](https://rog-forum.asus.com/t5/intel-700-600-series/i-think-my-memory-temps-are-too-high/td-p/904555)
- **TechPowerUp thermal analysis (snippets; the article is about two years old):** — [TechPowerUp DDR5 Thermal Testing & Analysis](https://www.techpowerup.com/review/ddr5-temperature-variable-analysis/4.html)
  - Temperature rises with frequency and voltage.
  - One CL24 setting needed 1.50 V and "would error out if the temperature exceeded 43 C".
  - The maximum tREFI for SK Hynix A-die "is strictly constrained by temperature". The author notes a limited sample.
  - With heat spreaders designed for extreme cooling, the DRAM-to-SPD reading deviation was only 1-3 C.
- **TechPowerUp kit reviews (snippets; which review carries which statement was not confirmed):** Hynix A-die "needs to stay below 50 C when pushing past 7600 MT/s"; reaching 8000 CL36 at 1.435 V needed a fan, "because without it, TM5 errors were unavoidable". — [TechPowerUp Team Group Delta DDR5-7200 review](https://www.techpowerup.com/review/team-group-t-force-delta-rgb-ddr5-7200-cl34-2x-16-gb/8.html); [TechPowerUp G.Skill Trident Z5 DDR5-6800 review](https://www.techpowerup.com/review/g-skill-trident-z5-ddr5-6800-cl34-2x-16-gb/8.html)
- **Hub sensor vs. real temperature (Igor's Lab, snippets):** in one test the SPD hub read about 60 C while the hotspot reached nearly 72 C. The rough rule is to add about 13 C plus 5 C to the hub value. The reviewer's scale puts "maximum" at 90-95 C and "too hot" above 95 C. — [Igor's Lab: how hot is DDR5 really](https://www.igorslab.de/en/how-hot-is-ddr5-memory-really-reading-value-from-spd-stroke-vs-real-measurement-at-module-investigative/)
- **Missing sensors (Igor's Lab, snippet):** some Micron-based DDR5, tested in a Corsair Dominator 5200 kit, has no readable temperature sensors. — [Igor's Lab: Micron DDR5 without sensors](https://www.igorslab.de/en/ddr5-memory-from-micron-comes-without-temperature-sensors-blind-flight-for-the-user-and-real-measurements-as-an-aid/)
- **Low-quality aggregator (snippet):** desktop DDR5 "can be unstable at temperatures as low as 55 C", which means the system is already near its stability limit, not that the RAM is rated that low. — [NoobFeed](https://www.noobfeed.com/hardware/ddr5-memory-overheating-risks)
- **GPU heat:** stress the GPU during memory tests, since GPU and CPU heat can raise RAM temperatures and cause gaming crashes that memory tests miss. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **Active cooling example (snippet, headline only):** a roughly $25 Corsair Vengeance Airflow cooler reduced bare RAM temperatures by up to 41% in one server-RAM test. — [Tom's Hardware](https://www.tomshardware.com/pc-components/ram/usd25-active-memory-cooler-reduces-temperatures-of-naked-ram-by-up-to-41-percent-corsair-vengeance-airflow-cooler-prevents-768gb-ddr5-6400-of-server-ram-from-overheating)

### Inferences
- **Working target for an "extremely stable" daily profile:** keep the SPD hub reading at or below about 50 C during the worst realistic case, which is memory test plus GPU load in a closed case. Treat any error that first appears above about 50 C as thermal until proven otherwise. This is a conservative reading of anecdotal thresholds (43-55 C), not a specification.
- **Thermal test:** if a profile passes with a fan on the DIMMs and fails without it, or passes with the side panel open and fails closed, the cause is heat. The choice is then more airflow, lower DRAM voltage, or a lower speed.
- **Mitigations in order of effort:** raise front intake and top/rear exhaust fan speeds; set a fan curve tied to a motherboard or DIMM temperature sensor; add a small fan aimed at the DIMMs (a clip-on RAM cooler or a 92/120 mm fan). A liquid CPU cooler removes the CPU fan's incidental airflow over the DIMMs, which makes a dedicated fan more useful. This last point is reasoning, not a sourced measurement.
- **Monitoring:** log the DIMM "SPD Hub Temperature" sensors for both sticks during every test and record the maximum next to the pass/fail result.

### Gaps
- No Corsair, SK Hynix or JEDEC first-party statement on DDR5 operating temperature was retrieved. The widely quoted JEDEC figures (normal range to 85 C, extended to 95 C) could not be confirmed from a primary source here.
- No source gives a Hynix M-die-specific error threshold. The Hynix-specific data found concerns A-die. The "50-55 C" figure is forum-level and kit- and profile-dependent. One further forum report, whose source thread was not confirmed, put first errors as high as 78 C.
- No measurement was found of DIMM temperature at 1.40-1.45 V specifically, or of the temperature rise caused by an RTX 3090 below the DIMMs. Nothing confirms that HWiNFO and iCUE both expose this Corsair kit's sensors. The owner must measure these.

## 6. Should memory be tested while the GPU is loaded, and how?

### Takeaway
Yes. The most-cited guide explicitly says to stress the GPU during memory tests, because GPU heat raises DIMM temperature and produces gaming crashes that a cold memory test misses. No standardised combined procedure was found; the plan below is a reasoned one.

### Cited Findings
- "Stress your GPU during memory tests, since GPU and CPU heat can raise RAM temperatures and cause gaming crashes that memory tests miss." — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- For AMD platforms the same guide runs OCCT's VRAM test at maximum utilisation alongside Prime95 Large FFTs. This shows a combined CPU/RAM and GPU load is an established pattern. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- OCCT v17's memory test allows custom scenarios that pair full memory load with AVX2 or SSE CPU load (snippet). — [TechSpot](https://www.techspot.com/news/112972-occt-17-introduces-redesigned-modular-memory-test.html)
- TM5 can only test memory that is free, and warns when Windows starts paging. Watch "Pages per second": yellow from 10, and steady hundreds mean paging. — [testmem5.com](https://testmem5.com/)

### Inferences
- **Combined-test method** (not a quoted procedure):
  1. Start a looping GPU load first: a 3D stress loop or benchmark in a window, or a GPU stress test.
  2. Let it reach steady temperature, about 10-15 minutes.
  3. Start TM5 or Karhu, leaving a few GB free for the GPU workload so Windows does not page.
  4. Run at least 60 minutes past thermal equilibrium, logging DIMM hub temperatures.
- If an error occurs in the combined test, add a fan on the DIMMs and rerun unchanged. That separates heat from GPU-load side effects such as power draw or a marginal CPU.
- Bootable MemTest86 cannot load the GPU, so it never tests the hot-case condition. It is a hardware-defect screen, not a heat-soak test.
- Run the cold test first and the combined test second. If both ran together from the start, a failure could not be attributed.

### Gaps
- No published step-by-step combined RAM + GPU test from Buildzoid, the overclock.net thread or the r/overclocking wiki was retrieved. Which GPU load tool people pair with which RAM tester is therefore not sourced.

## 7. Does iCUE or other RGB / monitoring software interfere with testing, and should it be closed?

### Takeaway
There are user reports, not vendor-confirmed, that several programs talking to the DIMMs over the same SMBus at once (iCUE, HWiNFO, OpenRGB, board RGB software) cause sensor glitches and occasionally corrupted SPD data. No evidence was found that iCUE causes memory test errors. The cautious practice is to run only one SMBus-polling tool during tests and close the RGB software.

### Cited Findings
- A Corsair community thread alleges iCUE 5 corrupted SPD data on RAM modules, including non-RGB ones, by writing without waiting for the SMBus to be free (snippet, user allegation). — [Corsair forum: iCUE 5 corrupting SPD data](https://forum.corsair.com/forums/topic/184617-corsair-icue-5-corrupting-spd-data-on-ram-modules/)
- Corsair's support article describes iCUE flagging SPD corruption ("Warning: DRAM Issue") and attempting an automatic repair, which requires SPD write access enabled in the BIOS. Persistent warnings mean contacting support (snippet; the article is DDR4-oriented). — [Corsair: DRAM issue warning in iCUE](https://www.corsair.com/explorer/diy-builder/memory/what-should-i-do-if-i-get-a-warning-dram-issue-in-icue/)
- HWiNFO forum users report DDR5 PMIC and SPD sensor readings greying out or spiking, and Corsair DDR5 lighting failing while HWiNFO runs. The HWiNFO developer reportedly suggested another application was interfering with the SMBus (snippet). — [HWiNFO forum, iCUE tag](https://www.hwinfo.com/forum/tags/icue/)
- A TechPowerUp forum post names OpenRGB as a frequent cause of DDR5 SPD corruption and mentions a recovery tool (snippet, user claim). — [TechPowerUp forum post](https://www.techpowerup.com/forums/goto/post?id=5560137)
- TM5 can only test memory not held by Windows and open programs; closing background apps is among its listed fixes for allocation errors. — [testmem5.com](https://testmem5.com/)

### Inferences
- During stability runs, exit iCUE fully (including its background service if practical) and Armoury Crate / Aura, and use HWiNFO alone for DIMM temperature logging. Alternatively use iCUE alone. Do not run both polling the DIMMs at once. This avoids SMBus collisions, frees RAM for the tester and removes a variable.
- The CPU cooler here is also controlled by iCUE. Before closing iCUE, confirm the pump and fan curves persist: either save them to the device as a hardware profile or connect the fans to motherboard headers with a BIOS curve. Otherwise closing iCUE could change cooling mid-test. This follows from the setup; it is not a sourced claim.
- If the BIOS offers an SPD write-protect option, leaving it enabled protects the SPD from stray writes. Corsair's article implies iCUE needs write access only for repairs. Lighting control uses a different mechanism and is not covered by the sources.
- SPD corruption changes what the BIOS reads (XMP tables, module identity). It does not create the bit-flip errors a memory tester reports. Garbage XMP data or a module that is no longer recognised is a different problem from test errors.

### Gaps
- No Corsair, ASUS or HWiNFO first-party statement was retrieved that confirms or denies SMBus conflicts on DDR5. All of it is forum-level and disputed (one HWiNFO forum user disputes that RGB software is the cause).
- Whether iCUE's presence changes memory test outcomes was not addressed by any source found.
- The ASUS BIOS setting name and default for SPD write protection on the Z790-F was not verified.

## 8. After memory passes: whole-system checks for a 14900K and symptoms of remaining instability

### Takeaway
A 14900K needs a separate CPU-side check, because Raptor Lake's known "Vmin shift" degradation produces crashes that look like memory or GPU faults. Intel's official position is Intel Default Settings plus a BIOS with microcode 0x12F or later. The tell-tale symptoms are shader or Oodle decompression failures, false "out of video memory" messages, and crashes in heavily threaded programs. RAD says affected machines also fail standard tools such as Cinebench, Prime95, RealBench and Handbrake.

### Cited Findings
- **Intel:** "Intel recommends that users adhere to the relevant Intel Default Settings in BIOS" and "ensure that their systems are running the latest BIOS version containing Microcode 0x12F or later". The issue affects "some Intel Core 13th and 14th Gen desktop processors". Warranty was extended by two years, to up to five years from purchase. The article was last reviewed 07/21/2026. — [Intel support article 000102331](https://www.intel.com/content/www/us/en/support/articles/000102331/processors.html)
- **Symptoms listed by RAD Game Tools:** — [RAD Game Tools: Oodle and Intel 13th/14th gen](https://www.radgametools.com/oodleintel.htm)
  - Unreal Engine startup failure: "DecompressShader(): Could not decompress shader (GetShaderCompressionFormat=Oodle)".
  - Oodle decompression failures.
  - General instability.
  - Crashes in programs that heavily use many threads.
  - Spurious "out of video memory" errors that are actually caused by the CPU.
- **Stress tools named by RAD:** "Machines that suffer from this instability will also exhibit failures in standard benchmark and stress test programs". Crashes are reported in RealBench, CineBench, Prime95, Handbrake, Visual Studio and Adobe Premiere. — [RAD Game Tools: Oodle and Intel 13th/14th gen](https://www.radgametools.com/oodleintel.htm)
- **Root cause and reversibility:** Intel confirmed "rapid aging of clock signal circuitry in the chip". RAD states the wear is irreversible and that software or BIOS fixes cannot help once crashes begin. Affected parts must be replaced, and BIOS updates should be installed "ASAP before symptoms manifest". — [RAD Game Tools: Oodle and Intel 13th/14th gen](https://www.radgametools.com/oodleintel.htm)
- **Forum caveats (snippets, unverified):** some BIOS releases may not yet include 0x12F; one user reports instability after 0x12F with a previously undervolted 14900K; a BIOS update can re-enable undervolt protection. — [Intel Community: 0x12F update thread](https://community.intel.com/t5/Mobile-and-Desktop-Processors/Intel-Core-13th-and-14th-Gen-Vmin-Shift-Instabilty-Update-New/m-p/1686948)
- **y-cruncher in-cache tests:** BBP and SFT are "designed to stay in cache and avoid the memory bottleneck", and SNT/SVT are small in-cache versions of N63/VT3. These load the CPU without depending on RAM. Soft errors report the logical core number. — [y-cruncher version history](https://numberworld.org/y-cruncher/version_history.html)
- **OCCT Large AVX2 CPU test (Normal mode)** stresses CPU and RAM together. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **File corruption:** data corruption is possible when RAM is unstable; run `sfc /scannow` periodically. — [MemTestHelper OC guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)
- **Level1Techs crash-log analysis (snippet, second-hand):** 1,431 of 1,584 logged decompression errors were attributed to 13th/14th-gen Intel CPUs. — [The Register](https://www.theregister.com/2024/02/23/intel_core_13th_crash/)

### Inferences
- **Whole-system sequence after memory passes** (synthesis; durations are conservative choices, not sourced standards):
  1. Confirm the BIOS microcode is 0x12F or later and note which power profile is active.
  2. y-cruncher in-cache tests (BBP, SFTv4, SNT, SVT) for 30-60 minutes for CPU-only stability. A failure here with memory at JEDEC is a CPU problem.
  3. Cinebench multi-core, looped for 30 minutes. Watch for crashes and for scores that drop from thermal throttling.
  4. OCCT CPU (Large, AVX2, Normal) for the free 1 hour.
  5. A real-world decompression or shader workload: install or verify a large game, let an Unreal Engine title compile shaders, or run a large 7-Zip or Handbrake job. These are the workloads in which the Raptor Lake failures were first noticed.
  6. Several days of normal use while watching Windows Event Viewer for WHEA-Logger entries.
- **Symptoms that mean "not stable yet":**
  - any WHEA-Logger event;
  - game crashes at shader compilation or loading screens;
  - "out of video memory" on a 24 GB card;
  - installer or archive CRC or decompression errors;
  - browser tabs crashing;
  - `sfc /scannow` finding corruption;
  - a blue screen;
  - a memory test that used to pass now failing.
- **A previous CPU had memory errors at 6400 in this board.** One explanation worth excluding is that the earlier CPU was degraded, since Vmin-shift symptoms can look like memory errors. The other is that the board, DIMMs or heat are the common factor. The single-stick JEDEC test (question 4) plus the CPU-only in-cache test separate these two.
- For the stated goal of an extremely stable system, CPU testing should be done at the Intel Default Settings profile Intel recommends. Any undervolt or raised power limit is a separate variable to validate afterwards.

### Gaps
- No Intel-published test procedure was found for detecting Vmin-shift degradation. Intel's article describes neither symptoms nor a test.
- Recommended durations for Cinebench loops, OCCT CPU and y-cruncher on a 14900K from Buildzoid, SkatterBencher or Hardware Unboxed were not retrieved. The durations above are conservative choices.
- Which BIOS version for the ROG STRIX Z790-F GAMING WIFI carries microcode 0x12F (or anything newer) was not checked.
