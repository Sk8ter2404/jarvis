# Start at DDR5-6000 and make 6400 earn it

The evidence supports the starting-point advice almost line for line: run **Intel Default Settings on the Performance sub-profile**, load **XMP II**, drop **DRAM Frequency to DDR5-6000** while keeping the kit's 36-46-46-116 timings and 1.40 V, and type in the three CPU-side memory voltages by hand (System Agent 1.15 V, IVR Transmitter VDDQ 1.25 V, Memory Controller 1.30 V) instead of leaving them on Auto. DDR5-7200 XMP should not be a goal on this board: ASUS's own public validation for Corsair 2 x 24 GB kits on the original Z790-F stops at 7000, Intel guarantees only 5600, every owner report found for this board at 7200 or above is a failure report, and the measured gaming gain from 6000 to 7200 on this CPU family is about 3% with a far faster graphics card than an RTX 3090. Three corrections matter. First, test the machine with XMP off before anything else, because memory errors on this board across two speeds with the old 13900K never had their cause identified. Second, treat 6800 as a margin check for 6400 and not as a daily target, since each 400 MT/s step is worth roughly 1%. Third, leave the CPU voltage controls (SVID Behavior, load lines, IA VR Voltage Limit) on Auto to begin with and measure in Windows before changing any of them, because the expert advice there is openly contradictory. The evidence is weakest in three places: nobody has published a stress-tested result for this exact board, CPU and kit; every "safe" number for the three memory-controller voltages is community opinion with no Intel or ASUS figure behind it; and ASUS does not say which microcode BIOS 3301 carries, so that has to be read off the machine.

## The earlier advice holds, with a few additions

The table below gives a verdict on each item of the advice the owner already has. The sections after it explain the reasoning and the sources.

| Advice already given | Verdict | Correction or condition |
|---|---|---|
| Intel Default Settings = Performance | Confirmed | Both Performance and Extreme are Intel-approved; Performance lowers the current limit from 400 A to 307 A. The numbers come from one measurement on a different ASUS Z790 board. |
| Ai Overclock Tuner = XMP II | Confirmed | XMP I is the fallback if XMP II fails. Never use XMP Tweaked. |
| DRAM Frequency = DDR5-6000, keep 36-46-46-116, 1.40 V | Confirmed | Also set DRAM Command Rate to 2N and leave High DRAM Voltage Mode off. |
| CPU System Agent Voltage 1.15 V | Confirmed as a starting value | Community ranges only. Too much and too little produce the same symptoms, so test in both directions if errors appear. |
| IVR Transmitter VDDQ Voltage 1.25 V | Confirmed as a starting value | Same caveat. |
| Memory Controller Voltage 1.30 V | Confirmed as a starting value | Same caveat. |
| MCH Full Check = Enabled | Confirmed | This one is in the ASUS manual. |
| MRC Fast Boot = Disabled during testing | Confirmed | Turn it back on once the configuration has passed everything. |
| Step up to 6400, possibly 6800 | Partly corrected | 6400 is a reasonable test. 6800 is useful only to prove 6400 has margin. Daily speed should sit one step below the highest speed that passes the full plan. |
| (not in the advice) | Added | Run a stock baseline first (XMP off): MemTest86 on the RAM and a CPU-only stress pass. Check CPU temperature at 253 W before any memory tuning. |

## 6000 is the proven speed, and 7200 is past what ASUS validated

**Official figures.** ASUS advertises the board at "7800+(OC)" and 192 GB, but only 4800 through 5600 are listed without the overclocking tag; every speed from 5800 up is marked "(OC)", and a footnote says supported speeds vary with the CPU and memory configuration ([ASUS spec page](https://rog.asus.com/us/motherboards/rog-strix/rog-strix-z790-f-gaming-wifi-model/spec/)). Intel's guarantee for the i9-14900K is **"Up to DDR5 5600 MT/s"** and 192 GB ([Intel i9-14900K specifications](https://www.intel.com/content/www/us/en/products/sku/236773/intel-core-i9-processor-14900k-36m-cache-up-to-6-00-ghz/specifications.html)). So any XMP speed, including the 6000 fallback, is an overclock in Intel's terms. The strongest vendor statement that applies to this exact board and this type of kit is an ASUS press release from March 2023 saying its boards were tested with Corsair Vengeance 2 x 24 GB **DDR5-7000** modules, with BIOS 0816 or later required on the ROG STRIX Z790-F GAMING WIFI ([ASUS press release](https://press.asus.com/news/press-releases/asus-intel-700-600-series-motherboards)); ASUS added that those kits need a 13th Gen CPU to reach full speed ([ASUS Edge Up](https://edgeup.asus.com/2023/access-the-latest-48gb-ddr5-7000-memory-kits-with-asus-motherboards/)). A 7200 kit asks for one step more than ASUS announced. The "8000+" figure belongs to the Z790-F II, a different board, and does not apply here. The official memory compatibility list for this board could not be retrieved, so this report makes no claim about whether the owner's exact part number is on it; that can be checked by hand on the board's support page.

**Owner reports.** Three threads, with four owners between them, describe XMP at 7200 or higher failing on this exact board: a four-stick 7200 build that would not boot until dropped to 6400 ([ROG forum thread 984348](https://rog-forum.asus.com/t5/intel-700-600-series/xmp-problem-with-7200mhz-ram-rog-strix-z790-f-gaming-wifi/td-p/984348)), a thread where one owner blue-screened after about 30 minutes with any XMP profile and another found a 7800 kit unstable even when clocked down to 7200 ([ROG forum thread 920589](https://rog-forum.asus.com/t5/gaming-motherboards/asus-z790-f-xmp-problems/td-p/920589)), and a 13900K owner with four 7200 sticks running at 5400 instead ([ZenTalk thread 512784](https://zentalk.asus.com/t5/others/xpm-doesnt-work/m-p/512784)). No report was found of 7200 XMP passing a named stress test on a Z790-F, and no report was found of 6400 failing on one. These counts deserve caution. Every one of these threads was read only as a search-engine excerpt because the forums blocked direct access, most involve four sticks or faster kits, none is a confirmed 2 x 24 GB 7200 kit, and forums over-represent failures.

**What the owner's own history means.** 6400 failing with only two sticks on the old 13900K is worse than the typical report for this board. The plausible causes are a weak or degraded memory controller in that particular CPU, a marginal stick, heat from the RTX 3090 sitting under the memory, or Auto voltages that were too high. None has been ruled out. One sibling-board case shows the CPU explanation is real: a Strix Z790-A II owner whose 14900K crashed under XMP "ended up replacing the 14900K and it works fine now - stable at 7200 MT/s" ([ROG forum thread 975948](https://rog-forum.asus.com/t5/intel-700-600-series/rog-strix-z790-a-gaming-wifi-ii-unstable-xmp/td-p/975948)). The opposite also happens: an owner with a replacement 14900K on a Strix Z790-A found a four-stick 6800 kit that had worked on two earlier CPUs now crashed ([Intel community thread](https://community.intel.com/t5/Mobile-and-Desktop-Processors/14900k-DDR5-6800mhz-XMP-fail/td-p/1626392)). The new 14900K therefore resets the question in both directions, and only testing answers it.

**The memory chips are not the limit.** A teardown of Corsair's DDR5-7200 C36 2 x 24 GB kit found SK hynix M-die chips, an XMP profile of 7200 36-46-46-116 at 1.4 V, and enough headroom to run 7800 at 1.45 V, but on a two-slot overclocking board, not a four-slot Strix ([Tom's Hardware review](https://www.tomshardware.com/reviews/corsair-dominator-titanium-first-edition-ddr5-7200-c36-2x24gb-review)). Corsair has also sold 2 x 24 GB kits with Micron-family chips, so the owner should read the version code on the stick label; a quality list for another board shows a Corsair 24 GB kit with version 5.53.13 as Hynix M-die and one with version 3.53.02 as SpecTek ([NZXT N7 Z790 QVL](https://cdn-g.nzxt.com/dl/1714373290-n7-z790-memory-qvl_240426.pdf)). That the owner's kit is Hynix is a well-founded inference, not a confirmed fact. On this build the limits are the board's four-slot trace layout and the individual CPU's memory controller.

**The real performance difference is small.** Hardware Unboxed's test of a 13900K with an RTX 4090 at 1080p found that moving from DDR5-4800 CL40 to DDR5-6000 CL30 gained 8 to 9% on average, and that going on to 7200 CL32 "can bring out another 3 percent, a difference that is measurable but not really noticeable" ([PCWorld](https://www.pcworld.com/article/2030982/fast-ram-this-is-how-important-the-ram-clock-is-for-the-gaming-pc.html)). In content creation on a 13900K, DDR5-6400 XMP scored about 4% above 5600 overall, CPU rendering showed no significant effect, and the workstation builder that ran the test keeps its own systems at the CPU maker's supported speed because pushing higher "can result in a higher likelihood of Windows BSODs and applications crashing" ([Puget Systems](https://www.pugetsystems.com/labs/articles/impact-of-ddr5-speed-on-content-creation-performance-2023-update/)). No source measured 6400 or 6800 directly against 6000 on this CPU family; interpolating the 3% figure gives about 1% for 6000 to 6400 and about 2% for 6000 to 6800. With an RTX 3090 the graphics card is the limit more often than in those tests, so the real gap in this PC is at or below those numbers and effectively nil at 1440p or 4K.

**Recommendation.** Run **DDR5-6000** first. It worked on the old CPU, it sits in the range Z790-F owners fall back to, and it gives up about 3% at most against a speed this board has never been shown to hold. Test **6400** only after 6000 passes the whole plan below. Run 6400 daily only if it passes everything including the heat-soak test, and preferably only if 6800 also passes, so that the daily setting has a step of margin behind it. If 6000 itself fails on the new CPU, drop to **5600**, the speed Intel guarantees, with the same timings.

## Three manual voltages replace Auto, and no vendor publishes a safe number

A DDR5 memory setup on this platform has two sides. The sticks have their own supply (DRAM VDD and VDDQ). The CPU's memory controller has three: System Agent (SA), the transmitter voltage (IVR Transmitter VDDQ, often called TX VDDQ) and Memory Controller Voltage (MC, also called VDD2). The exact ASUS names and ranges are in the series BIOS manual: `DRAM VDD Voltage` and `DRAM VDDQ Voltage` run up to 1.435 V unless `High DRAM Voltage Mode` is enabled, `CPU System Agent Voltage` has a Manual Mode with an override field, and `IVR Transmitter VDDQ Voltage` and `Memory Controller Voltage` sit under `Advanced Memory Voltages` ([ASUS BIOS manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)). That manual covers the whole Strix Z790 family, so an item it lists can be missing on this board.

**The evidence here is community-level only.** Neither Intel, ASUS nor Corsair publishes per-speed targets or safe maximums for SA, TX VDDQ or MC. One widely used reference, which its author calls "very approximate guidelines based on my personal opinion", gives working ranges of SA 1.10 to 1.30 V, TX VDDQ 1.20 to 1.40 V and MC 1.25 to 1.45 V, with "not recommended" marks above 1.40, 1.45 and 1.50 V respectively, and notes that SA can come down to 1.10 to 1.15 V while stability holds ([pakt.cc](https://pakt.cc/en/ddr5/voltages/)). A second guide gives daily ranges of SA 1.10 to 1.25 V, TX VDDQ 1.20 to 1.40 V, MC 1.25 to 1.40 V and DRAM 1.30 to 1.40 V ([WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)). The advised 1.15 / 1.25 / 1.30 V sits at the bottom of both, which is the right place for a speed far below the kit's rating. The ceiling is contested: one well-known overclocker is on record using SA 1.35 V and calling up to 1.45 V safe ([Buildzoid Patreon post](https://www.patreon.com/buildzoid/posts/ddr5-7000-2x16gb-74008621)), a figure seen only as an excerpt and from a different board.

**Why not Auto.** ASUS does not document what Auto picks. Owners report Auto SA with XMP on at roughly 1.25 to 1.35 V, and one reported the system hard-locking because XMP set SA to 1.25 V ([overclock.net thread](https://www.overclock.net/threads/14900k-14900k-cpu-sa-voltage-issue-freezing-problem-and-solved.1808469/)); several fixed freezes by lowering SA by hand, with the best value varying from 1.15 to 1.25 V by CPU ([overclock.net tuning thread](https://www.overclock.net/threads/asus-maximus-z790-and-intel-i9-13900k-14900k-an-overclocking-and-tuning-guide.1801569/page-8)). Both guides say too much voltage on these rails hurts stability in the same way as too little ([pakt.cc](https://pakt.cc/en/ddr5/voltages/), [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)). This is a credible explanation for part of the owner's old trouble at 6400, though it cannot be proven after the fact. The practical benefit of manual values is that they are known and identical on every boot.

**Voltages per speed step.** No source gives a per-speed table for this kit on a 14900K. The table below is a synthesis of the cited ranges, biased low, and each row needs validating on this CPU. The useful result is that the 6000 values are still inside the range for 6400 and at the bottom of the range for 6800, so the first attempt at each step changes only the frequency.

| Speed | DRAM VDD / VDDQ | SA | TX VDDQ | MC | If it fails, in this order |
|---|---|---|---|---|---|
| DDR5-6000 | 1.40 / 1.40 V | 1.15 V | 1.25 V | 1.30 V | Try SA 1.10 V and 1.20 V; then compare XMP I |
| DDR5-6400 | 1.40 / 1.40 V | 1.15 V (range 1.12 to 1.18) | 1.25 V | 1.30 V | MC to 1.325 V, then SA up or down by 0.02 to 0.03 V |
| DDR5-6800 | 1.40 / 1.40 V | 1.15 V (range 1.15 to 1.20) | 1.25 V (range 1.25 to 1.30) | 1.30 V (range 1.30 to 1.35) | MC to 1.35 V, then TX VDDQ to 1.30 V, then SA to 1.18 to 1.20 V |

One guide's rule is to add Memory Controller voltage in small steps before raising SA when a frequency will not train ([WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)). Change one rail at a time and retest. For this build, stop at SA 1.25 V, TX VDDQ 1.35 V, MC 1.40 V and DRAM 1.435 V; those ceilings are this report's conservative choice, set inside every cited working range. If a speed needs more than that, the answer is the lower speed. Keep DRAM voltage at 1.40 V, the kit's own tested XMP voltage ([Corsair product page](https://www.corsair.com/se/sv/p/memory/cmk48gx5m2b7200c36/vengeance-48gb-2x24gb-ddr5-dram-7200mts-cl36-memory-kit-cmk48gx5m2b7200c36)); there is no reason to exceed it at a lower frequency.

**Which ASUS options to use.** The manual defines XMP I as the kit's four primary timings plus "other memory parameters optimized by ASUS", XMP II as "the DIMM's complete default XMP profile", and XMP Tweaked as the profile "with tweaks for improved performance" ([ASUS BIOS manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)). ASUS says of Tweaked: "an aggressive overclocking profile. There's no guarantee of stability" ([ASUS FAQ 1042256](https://www.asus.com/sg/support/FAQ/1042256)). XMP II is the configuration Corsair actually tested, so it is the defensible base; forum anecdotes go both ways on XMP I versus II, so if XMP II fails at 6000, try XMP I before touching voltages. Keeping the XMP timings and lowering only `DRAM Frequency` is the commonly recommended low-risk method ([Steam discussion](https://steamcommunity.com/discussions/forum/11/5540052310305669157)), and it loosens every timing in real time: CL36 is 10.0 ns at 7200 and 12.0 ns at 6000. Tightening timings is optional and belongs after the base has passed. Set `DRAM Command Rate` to 2N explicitly and leave the gear setting (`Memory Controller : DRAM Frequency Ratio`) on Auto or 1:2. `MCH Full Check` should be Enabled; the manual's own text is "Enable this item to enhance the system stability." Leave everything under `Memory Training Algorithms`, `RTL IOL Control` and `Skew Control` on Auto, and never touch `Controller 0/1, Channel 0/1 Control`, which switches memory channels off.

**Which ASUS options to avoid.** DIMM Flex depends on a hardware circuit found on the newer boards, including the Z790-F II, and "updating the BIOS on older ones won't let you access it" ([HWCooling](https://www.hwcooling.net/en/asus-dimm-flex-if-fast-memory-then-managed-dynamically/)); the original Z790-F's spec page lists neither DIMM Flex nor DIMM Fit. If either appears on screen, leave DIMM Flex disabled, because it works through XMP Tweaked. DIMM Fit is an hours-long automatic tuning routine ([ASUS FAQ 1054249](https://www.asus.com/support/faq/1054249/)) whose result would still need the same stress tests, so the plan does not depend on it. `MRC Fast Boot` reuses a saved memory-training result; with it disabled the board retrains on every boot, which exposes settings that only pass on a lucky training. A ROG forum answer says it can be enabled once CPU and memory stability is assured ([ROG forum thread 980779](https://rog-forum.asus.com/t5/intel-700-600-series/mrc-fast-boot/td-p/980779)).

## Intel defaults on BIOS 3301 are right, and the voltage tweaks can wait

**BIOS 3301.** ASUS lists BIOS 3301 for this exact board with a release date of 2026/11/10, the single line "Enhanced overall system performance, security and device compatibility", and Intel ME 16.1.40.2765 ([ASUS BIOS list for the Z790-F](https://rog.asus.com/us/motherboards/rog-strix/rog-strix-z790-f-gaming-wifi-model/helpdesk_bios/)). **ASUS does not state the microcode revision in 3301.** The last revision named in this board's changelog is 0x12F in BIOS 3001 (May 2025); BIOS 3202 (August 2026) mentions "Intel IPU 2026.1 microcode", which Intel's release notes identify as 0x133 for this CPU, and Intel published 0x137 in August 2026 ([Intel microcode release notes](https://raw.githubusercontent.com/intel/Intel-Linux-Processor-Microcode-Data-Files/main/releasenote.md)). The revision in 3301 is therefore most likely 0x133 or 0x137, and the owner should read it in HWiNFO64. Either satisfies Intel's requirement, which is "the latest BIOS version containing Microcode 0x12F or later" together with Intel Default Settings ([Intel support article 000102331](https://www.intel.com/content/www/us/en/support/articles/000102331/processors.html)). Intel describes the revisions after 0x12F as functional and security updates, not new fixes for the degradation problem. No owner problem reports specific to 3301 on this board were found, which is weak reassurance: the BIOS is about five weeks old and the forum most likely to carry such reports could not be read. Stay on 3301; the ME firmware does not roll back with the BIOS, so there is no clean downgrade.

**Why Intel defaults matter on this chip.** Intel traced the 13th and 14th Gen instability to a clock circuit in the core that ages under elevated voltage and temperature, and fixed four contributing causes with Intel Default Settings plus microcode 0x125, 0x129 and 0x12B ([Intel root-cause post](https://community.intel.com/t5/Processors/Intel-Core-13th-and-14th-Gen-Desktop-Instability-Root-Cause/m-p/1633442)), then 0x12F as a supplement ([Intel 0x12F post](https://community.intel.com/t5/Mobile-and-Desktop-Processors/Intel-Core-13th-and-14th-Gen-Vmin-Shift-Instabilty-Update-New/m-p/1686948)). Microcode prevents the damage but cannot repair a chip that already has it, and Intel extended the warranty by two years, up to five from purchase ([Intel support article 000102331](https://www.intel.com/content/www/us/en/support/articles/000102331/processors.html)). A new chip that has only ever run on BIOS 3301 starts with every mitigation in place. Keep the proof of purchase.

**Performance or Extreme.** This board's changelog confirms that BIOS 2301 introduced "Performance Preferences" with "Intel Default Settings (Performance/Extreme)" and "ASUS Advanced OC Profile". A measurement of ASUS firmware on a Maximus Z790 Dark Hero with a 14900K found Performance sets **253 W / 253 W with a 307 A current limit** and Extreme sets 253 W / 253 W with 400 A, both with MultiCore Enhancement disabled, while the ASUS Advanced OC Profile removes the limits (4096 W, 512 A) ([ComputerBase](https://www.computerbase.de/2024-07/asus-mainboard-intel-default-settings/)). Changing the owner's Extreme to Performance is confirmed as the stability-first choice: it stays inside Intel's guidance and lowers peak current. Two honest caveats apply. The numbers come from a different ASUS board, not this one. And Intel's own wording is to use the highest power profile the board supports ([Tom's Hardware](https://www.tomshardware.com/pc-components/cpus/intel-issues-official-statement-on-core-k-series-crashes-stick-to-intels-official-power-profiles)), which read literally points at Extreme; choosing Performance is this report's judgment, not Intel's instruction. `ASUS MultiCore Enhancement = Disabled - Enforce All limits` is correct as found.

**The 1.376 V reading is normal.** Owners of 14900K systems routinely report 1.3 to 1.45 V at idle and light load, when the chip sits at its highest clock ratios, and lower voltage under heavy all-core load; Intel staff give 1.72 V as the datasheet maximum ([Intel community thread](https://community.intel.com/t5/Processors/Another-14900k-voltage-post/m-p/1669072)). The BIOS screen is not a representative operating point. Judge voltage in Windows under load.

**The voltage-safety debate.** There is no Intel-published safe daily voltage below those official figures; everything tighter is community practice. The disagreement centres on `SVID Behavior`. ASUS-side and Intel-side forum guidance says to keep Intel Default Settings with SVID on "Intel's Fail Safe" ([ROG forum thread](https://rog-forum.asus.com/t5/intel-700-600-series/intel-sept-2024-update-on-instability-reports-on-intel-core-13th/m-p/1036190/highlight/true)); a widely mirrored statement from the overclocker Buildzoid says the opposite, "On Asus, you should never, ever use SVID 'Intel Fail-Safe'. It overvolts the CPU dramatically" ([TechPowerUp forum post](https://techpowerup.com/forums/goto/post?id=5234299)). One ASUS owner reported that moving from Fail Safe to Typical Scenario dropped load voltage from about 1.5 V to about 1.35 V ([Intel community thread](https://community.intel.com/t5/Mobile-and-Desktop-Processors/Increased-Vcore-After-Microcode-BIOS-Update/m-p/1626095)). When another owner lowered the AC load line and reported 10 °C lower temperatures, Intel's reply was that it "recommends users adhere to Intel Default Settings" ([Intel community thread](https://community.intel.com/t5/Processors/14700K-and-Asus-Z790-ProArt-Thoughts-on-lowering-AC-Loadline/m-p/1620760)). Most of these positions were seen only as excerpts.

The owner's board shows `SVID Behavior = Auto`, not Fail Safe. What Auto resolves to on BIOS 3301 is undocumented; one forum thread about a sibling board reports an ASUS representative saying Auto gives a lower AC load line than Fail Safe (0.5 against 1.1 milliohm) ([ROG forum thread](https://rog-forum.asus.com/t5/intel-700-600-series/1-557v-asus-rog-strix-z790-e-gaming-wifi-new-bios-high-voltage/td-p/1061258)). The recommendation is to **leave SVID Behavior on Auto, leave the load lines, IA CEP and Thermal Velocity Boost items on Auto, and measure.** Under a Cinebench multi-core loop, a load voltage of roughly 1.15 to 1.30 V is the range one ASUS Z790 guide treats as healthy, with about 1.4 V as an outer bound ([WebPCDesigns undervolting guide](https://webpcdesigns.com/blog/intel-13900k-14900k-undervolting-guide-asus-z790)). If the reading is well above that, Typical Scenario is the smallest community-endorsed change, to be made alone and retested. If the CPU fails the stock CPU tests on Auto, try Intel's Fail Safe as the vendor-endorsed check before blaming the chip. `IA VR Voltage Limit` stays on Auto: community values range from 1.30 V to 1.70 V with no authority behind any of them, and a cap set too low causes instability by itself. Microcode 0x129 and later already limits voltage requests above 1.55 V ([Tom's Hardware](https://www.tomshardware.com/pc-components/cpus/intel-details-microcode-update-patch-has-negligible-performance-impacts-requires-bios-update)).

**Temperature is the lever worth pulling.** Intel names temperature alongside voltage as the ageing stressor. Cooler testing on the 14900K found it reaches its maximum temperature and throttles without power limits "with even the strongest of liquid coolers", while a 200 W limit keeps it at "85C or below for all standard desktop coolers" ([Tom's Hardware](https://www.tomshardware.com/pc-components/cooling/lian-li-galahad-ii-360-lcd-aio-cooler-review/2), seen as an excerpt). A workstation builder measured the cost of dropping all the way to 125 W at under 4% in most creative applications and 11 to 18% in pure rendering benchmarks ([Puget Systems](https://www.pugetsystems.com/labs/articles/power-draw-and-cooling-14th-gen-intel-core-processors/)). The radiator size of the owner's cooler is unknown, so run a 10-minute Cinebench loop first. If the package temperature passes about 90 °C, set both package power limits to 200 to 220 W. Lowering a power limit is a reduction inside Intel's envelope, not a tweak that needs validating, and the loss at 200 to 220 W is smaller than the 125 W figures above, though no source measured it exactly.

## A stock baseline comes first, then one setting at a time

No single tool is enough. The community pattern is a bootable test for defective hardware (MemTest86), a Windows memory tester for the sticks (TestMem5, free; Karhu, about EUR 10), and y-cruncher, which is the most sensitive to the CPU's memory controller ([Hardwareluxx overview](https://www.hardwareluxx.de/community/threads/speichertestprogramme-2026.1195136/)). Older guides name a y-cruncher test called VST; it was removed in late 2023, and the current memory-heavy selection is FFTv4, N63 and VT3 ([y-cruncher version history](https://numberworld.org/y-cruncher/version_history.html)). TestMem5 0.13.1 ships with the configurations named below, needs administrator rights and an enabled page file, and stops at the first error ([testmem5.com](https://testmem5.com/)). The BIOS has its own MemTest86 launcher. WHEA, which appears throughout the plan, is the Windows hardware error log, read in Event Viewer under the source WHEA-Logger. The pass rule is the same everywhere: zero errors, and in ASUS's words "only a flawless or error free cycle is acceptable" ([ASUS ROG memtest guide](https://rog.asus.com/articles/guides/memtest-user-guide-for-rog-motherboards/)).

The plan is a synthesis of those sources, not a published procedure, and the durations are conservative choices. Any failure means stop, change one thing, and restart from stage 3.

| Stage | BIOS state | Test | Time | Pass |
|---|---|---|---|---|
| 1. RAM baseline | XMP off, Intel Default Settings (Performance) | MemTest86, default 4 passes, both sticks | 1 to 2 h | 0 errors |
| 2. CPU baseline | Same, XMP still off | y-cruncher in-cache tests (BBP, SFTv4, SNT, SVT) 30 to 60 min; Cinebench multi-core loop 30 min; OCCT CPU (Large, AVX2, Normal) 1 h | about 2.5 h | No crash, no error, no WHEA event; note peak temperature and load voltage |
| 3. Smoke test | DDR5-6000 settings from the sheet | y-cruncher FFTv4 + N63 + VT3, one loop each | 15 to 20 min | No error, crash or freeze |
| 4. Bootable check | Same | MemTest86, 4 passes | 1.5 to 3 h | 0 errors |
| 5. Memory controller | Same | y-cruncher FFTv4 + N63 + VT3 looping | 100 to 120 min | No error printed, no crash |
| 6. Sticks | Same | TestMem5, "Extreme @anta777", 3 cycles | overnight | 0 errors |
| 7. Second opinion (optional) | Same | Karhu to at least 6400%, or OCCT memory 30 min SSE + 30 min AVX | 1 h or more | 0 errors |
| 8. Heat soak | Same | Load the RTX 3090 for 10 to 15 min, then run TestMem5 alongside for 60 min or more | about 1.5 h | 0 errors; note peak DIMM temperature |
| 9. Retrain check | MRC Fast Boot still Disabled | Several cold boots and restarts, repeating stage 3 after some of them | spread over days | Boots every time, smoke test passes |
| 10. Real use | Same | A large game install or shader compile, a big 7-Zip or Handbrake job, then several days of normal use | days | No crash; no WHEA-Logger entries in Event Viewer |

After stage 10, set `MRC Fast Boot` to Enabled. To try 6400, change only `DRAM Frequency` and repeat stages 3 to 10. A y-cruncher command quoted in the overview thread covers stage 5: `y-cruncher.exe skip-warnings pause:-2 stress -D:600 -TL:6000 FFTv4 N63 VT3`; reading its flags as ten minutes per test and 100 minutes in total is this report's interpretation. The TestMem5 guide figure is 1.5 to 2 hours for three Extreme cycles on 16 GB ([MemTestHelper guide](https://github.com/integralfx/MemTestHelper/blob/oc-guide/DDR4%20OC%20Guide.md)); scaling that to 48 GB suggests 4.5 to 6 hours, which is an estimate to be checked against the first cycle. The same guide says to stress the GPU during memory tests, "since GPU and CPU heat can raise RAM temperatures and cause gaming crashes that memory tests miss". That matters here because the 3090 sits directly under the memory.

**Why the baseline stages are not optional.** MemTest86 with XMP off separates a defective stick from a speed problem. If stage 1 fails, test each stick alone in slot A2 at defaults; a stick that errors where the other passes is defective and should go back to Corsair, and both failing in A2 and then in B2 points at the board or CPU. Stage 2 clears the CPU while memory is at its safest setting, so a later error cannot be confused with a CPU fault. RAD Game Tools lists the signature of a degraded Raptor Lake chip as shader decompression failures, spurious "out of video memory" errors and crashes in heavily threaded programs, and notes such machines also fail standard stress tools ([RAD Game Tools](https://www.radgametools.com/oodleintel.htm)). There is no official test for this degradation; a new chip that fails stage 2 at stock settings on BIOS 3301 is a warranty case, not a tuning problem.

**How to read a failure.** No tool names the faulty part, and the TestMem5 developer says "the test number with the error means nothing". The table gives community rules of thumb, none of them vendor-documented.

| What happens | Most likely cause | First response |
|---|---|---|
| MemTest86 errors with XMP off, following one stick | Defective stick | Return the kit |
| y-cruncher VT3 or N63 fails within minutes while TestMem5 runs clean | Memory controller voltages, or the speed is too high for this CPU | Adjust MC, then SA in small steps both ways; otherwise drop a speed step |
| TestMem5 or Karhu errors from the start | DRAM voltage or timings | Confirm 1.40 V and the XMP timings loaded; try XMP I |
| Errors only after 30 to 60 minutes, or only with the GPU loaded | Heat | Aim a fan at the DIMMs and rerun unchanged |
| In-cache CPU tests fail or WHEA processor events appear even with XMP off | CPU side | Stop memory tuning; try SVID Intel's Fail Safe; consider Intel warranty |
| Passed for days, then fails after a reboot | Marginal memory training | Treat the speed as not stable; add margin or drop a step |

**Heat and software.** There is no vendor error threshold for DDR5 temperature. Forum reports cluster around overclocked DDR5 starting to error once the stick's sensor passes roughly 50 to 55 °C; one owner's errors began "right at 52 C and up" and stopped once fans kept the sticks cooler ([ROG forum thread](https://rog-forum.asus.com/t5/intel-700-600-series/g-skill-ddr5-6000-mhz-cl-36-z690-extreme-temperatures/td-p/900381)). Treat 50 °C as a working target, not a specification, and log the DIMM temperatures in every run. There are user reports, not confirmed by any vendor, that iCUE and HWiNFO reading the sticks at the same time cause sensor glitches, and no evidence that iCUE causes test errors. Because iCUE also controls the pump and fans, do not simply close it: either save the cooling curves to the device first and then use HWiNFO alone, or keep iCUE running and read DIMM temperature there.

## The two-GPU build needs no lane juggling, only a handful of resets

**Slots.** The original Z790-F has one CPU-wired slot, PCIEX16(G5); the two other long slots, PCIEX16(G4)_1 and PCIEX16(G4)_2, hang off the chipset at x4 maximum, and M.2_1 has its own CPU lanes ([ASUS user manual E20600](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG%20STRIX%20Z790-F%20GAMING%20WIFI/E20600_ROG_STRIX_Z790-F_GAMING_WIFI_UM_WEB.pdf)). The manual contains no lane-sharing or port-disabling rule of any kind. The RTX 3090 therefore keeps a full x16 link with the GTX 1650 SUPER installed, the 990 PRO in M.2_1 takes nothing from it, and the SATA drive on SATA6G_4 is unaffected by the M.2 drives. The series BIOS manual describes x8/x8 splitting and an M.2 that borrows graphics lanes; those items belong to sibling boards. The two chipset slots are electrically identical, so place the 1650 SUPER for airflow: PCIEX16(G4)_2 leaves a gap under a three-slot 3090 if the case has room, otherwise PCIEX16(G4)_1. The slot spacing was estimated from the manual's drawing, so check it against the actual build.

**Graphics settings.** Set `Above 4G Decoding` and `Re-Size BAR Support` to Enabled and `Launch CSM` to Disabled; ASUS states CSM must be disabled for Resizable BAR ([ASUS FAQ 1046107](https://www.asus.com/support/faq/1046107/)). The RTX 3090 supports the feature but "may require a VBIOS update" from the card's maker ([NVIDIA](https://www.nvidia.com/en-us/geforce/news/geforce-rtx-30-series-resizable-bar-support/)); the 1650 SUPER does not use it. No source was found either way on mixing the two, so coexistence is an inference from how the feature works per device.

**Storage.** The "Intel Rapid Storage Technology" toggle in EZ Mode is a RAID switch tied to the VMD controller ([ASUS BIOS manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)), and it has to match the state Windows was installed in. For separate drives with no RAID, off is correct. If Windows already boots normally after the reset, the setting matches and should be left alone; if Windows stops with INACCESSIBLE_BOOT_DEVICE, flip this toggle before trying anything else.

**Secure Boot, and a 2026 task.** ASUS documents that the default OS Type after a reset is "Other OS", which leaves Secure Boot off; Windows 11 wants "Windows UEFI mode" ([ASUS FAQ 1049829](https://www.asus.com/support/FAQ/1049829/)). Before changing it, retrieve the BitLocker recovery key or suspend BitLocker, since ASUS warns the system may ask for the key after firmware changes. Microsoft's 2011 Secure Boot certificates expired in June and October 2026 ([Microsoft KB5062710](https://support.microsoft.com/help/5062710)); ASUS's remedy, if Windows Update has not installed the 2023 certificates, is to clear and reinstall the default Secure Boot keys and run a scheduled task ([ASUS FAQ 1056845](https://www.asus.com/support/faq/1056845/)). Whether this PC needs that is unknown until the check in the Windows section is run. Keep `PTT` enabled and never use "TPM Clear" while BitLocker is active.

**Power management.** The one setting with a track record of trouble on ASUS Z690 and Z790 boards is `PCI Express Native Power Management`: owners, including an RTX 3090 owner, traced WHEA-Logger 17 errors to it being on ([ROG forum thread](https://rog-forum.asus.com/t5/previous-forum/rog-strix-z690a-gaming-wifi-whea-17-errors/td-p/879502/page/32)). Keep it Disabled. Keep CPU C-states on Auto with Enhanced C-States enabled; ASUS's notes for this board's BIOS 2703 say C1E stays on "reducing processor stress and maintaining stability per Intel's recommendation". Leave PCIe link speeds on Auto with both cards seated directly in the board, and force a lower generation only if a riser cable is in use or WHEA 17 events appear.

**Cooler headers.** The manual lists AIO_PUMP as "Full Speed" by default, which is right for an iCUE cooler that takes its control over USB. Both headers show a live reading on this PC (about 3075 RPM and 2350 RPM), so keep a low-speed limit on each as an independent failure alarm. Set `CPU Fan Speed Low Limit` to Ignore only if iCUE is configured to stop that fan completely, since a zero reading raises a CPU Fan Error at startup. Do not run Q-Fan Tuning on devices iCUE controls.

**Housekeeping.** ASUS states the Armoury Crate auto-installer "is defaulted as Enabled" ([ASUS FAQ 1043788](https://www.asus.com/support/FAQ/1043788)), so the reset turned it back on; disable it under Tool. Keep virtualization (VMX and VT-d) enabled for WSL2, Docker and Hyper-V. The reset defaults of most items in this section are not documented by ASUS, so the sheet says what the value should be, not whether it needs changing.

## Settings sheet, tab by tab

Evidence labels: **vendor-documented** means an ASUS, Intel, Microsoft, NVIDIA or Corsair document states it; **community consensus** means several independent enthusiast sources agree; **single-source** means one guide, post or measurement; **inference** means this report's reasoning from cited facts. Two warnings apply to the whole sheet. The memory option names come from the ASUS series manual and are exact, but the CPU power option names (SVID, load lines, IA VR Voltage Limit, package power limits, core temperature limit) were not verified against a document and should be matched on screen. The on-screen order within a tab can differ from the order below.

### Ai Tweaker

| Setting | Value | Evidence | Note |
|---|---|---|---|
| Performance Preferences | Intel Default Settings | vendor-documented | Intel's standing recommendation |
| Intel Default Settings (sub-option) | Performance (change from Extreme) | inference | 307 A instead of 400 A; numbers single-source from another ASUS board |
| Ai Overclock Tuner | XMP II | community consensus | Fallback XMP I; never XMP Tweaked (ASUS: no stability guarantee) |
| XMP (profile selector) | The DDR5-7200 36-46-46-116 1.40 V profile | vendor-documented | Some of these kits store a second, faster profile; do not pick it |
| BCLK Frequency : DRAM Frequency Ratio | Auto | inference | |
| Memory Controller : DRAM Frequency Ratio | Auto (or 1:2) | community consensus | This is the gear setting; Gear 2 is normal for DDR5 |
| DRAM Frequency | DDR5-6000 | community consensus | Choose an entry shown in white, not grey. Later test: DDR5-6400 |
| ASUS MultiCore Enhancement | Disabled - Enforce All limits (leave) | community consensus | Part of Intel Default Settings |
| SVID Behavior | Auto (leave) | inference | Contested; measure load voltage before changing |
| CPU core ratios and AI overclocking features | Auto / stock | inference | No CPU overclock while validating memory |
| DRAM Timing Control: four primary timings | 36-46-46-116 (confirm loaded, or type in) | community consensus | Do not tighten until the base passes |
| DRAM Timing Control: DRAM Command Rate | 2N | community consensus | Stops Auto choosing 1N |
| DRAM Timing Control: all other timings | Auto | inference | |
| DRAM Timing Control: MRC Fast Boot | Disabled during testing; Enabled after stage 10 | community consensus | |
| DRAM Timing Control: MCH Full Check | Enabled | vendor-documented | Manual: "enhance the system stability" |
| DRAM Timing Control: Mem Over Clock Fail Count, Training Profile, Mrc Training Loop Count, RxDfe, Dll_bwsel | Auto | inference | |
| DRAM Timing Control: Memory Training Algorithms, RTL IOL Control, Skew Control | Auto (all items) | single-source | Includes Round Trip Latency and VccDLL Bypass Training |
| DRAM Timing Control: Controller 0/1, Channel 0/1 Control | Enabled (do not touch) | vendor-documented | Disabling switches off a memory channel |
| DIMM Flex (if shown) | Disabled | single-source | Hardware reported absent on this board |
| DIMM Fit (if shown) | Not used | inference | Not listed in this board's specs |
| Tweaker's Paradise: Realtime Memory Timing | Disabled | inference | |
| DIGI+ VRM: CPU Load-line Calibration | Auto | inference | |
| Internal CPU Power Management: Long and Short Duration Package Power Limit | Auto (253 W); 200 to 220 W if Cinebench passes 90 °C | inference | Temperature data from reviewer tests |
| Internal CPU Power Management: IA AC Load Line, IA DC Load Line | Auto | inference | Contested; no vendor value |
| Internal CPU Power Management: IA CEP Enable | Auto / Enabled | inference | A protection Intel's defaults use |
| Internal CPU Power Management: IA VR Voltage Limit | Auto | inference | Community values disagree; a low cap causes instability |
| Internal CPU Power Management: Maximum CPU Core Temperature | Auto; optionally 90 | inference | Option name unverified |
| Thermal Velocity Boost items | Auto / Enabled | inference | Intel's 1.55 V cap relies on eTVB staying on |
| CPU core voltage controls (Global Core SVID Voltage, offsets) | Auto | inference | |
| CPU System Agent Voltage | Manual Mode; Override 1.150 V | community consensus (range), inference (exact value) | Ceiling 1.25 V; test lower as well as higher |
| DRAM VDD Voltage | 1.400 V | vendor-documented | Corsair's tested XMP voltage |
| DRAM VDDQ Voltage | 1.400 V | vendor-documented | |
| High DRAM Voltage Mode | Disabled | inference | Keeps the limit at 1.435 V |
| Advanced Memory Voltages: IVR Transmitter VDDQ Voltage | 1.250 V | community consensus (range), inference (exact value) | Ceiling 1.35 V |
| Advanced Memory Voltages: Memory Controller Voltage | 1.300 V | community consensus (range), inference (exact value) | Ceiling 1.40 V |
| Advanced Memory Voltages: Memory Controller Boot Voltage, calculation voltage bases, PMIC Voltages, SPD HUB items | Auto | single-source | |

### Advanced

| Setting | Value | Evidence | Note |
|---|---|---|---|
| Platform Misc Configuration: PCI Express Native Power Management | Disabled | community consensus | Linked to WHEA 17 errors on ASUS Z690/Z790 |
| Platform Misc Configuration: ASPM items, L1 Substates | Disabled or Auto | inference | |
| CPU Configuration: Intel (VMX) Virtualization Technology | Enabled | vendor-documented | Needed for WSL2, Docker, Hyper-V |
| CPU Configuration: CPU - Power Management Control: CPU C-states | Auto; Enhanced C-States Enabled | vendor-documented | ASUS notes cite Intel's recommendation |
| System Agent (SA) Configuration: VT-d | Enabled | community consensus | |
| System Agent (SA) Configuration: Graphics Configuration: Primary Display | Auto; PEG Slot if the startup screen appears on the wrong card | inference | |
| System Agent (SA) Configuration: VMD setup menu: Enable VMD controller | Disabled, provided Windows boots that way | community consensus | Must match how Windows was installed |
| SA and PCH PCI Express Configuration: link speeds | Auto | inference | Force lower only with a riser cable or WHEA 17 events |
| PCH Storage Configuration: Aggressive LPM support | Disabled | inference | For the SATA hard drive |
| PCH-FW Configuration: PTT | Enabled | vendor-documented | Windows 11 TPM |
| Trusted Computing: Pending operation | None | inference | Never TPM Clear with BitLocker on |
| PCI Subsystem Settings: Above 4G Decoding | Enabled | vendor-documented | |
| PCI Subsystem Settings: Re-Size BAR Support | Enabled | vendor-documented | Appears once Above 4G Decoding is on |
| PCI Subsystem Settings: SR-IOV Support | Disabled | single-source | |
| APM Configuration: Restore AC Power Loss | Last State, or Power Off if unattended restarts are unwanted | inference | |
| APM Configuration: ErP Ready | Disabled | inference | Enabling it switches off wake functions |
| Onboard Devices Configuration: Intel LAN, Wi-Fi Controller, Bluetooth Controller, USB Audio | Enabled if used | inference | |
| Onboard Devices Configuration: M.2 Configuration | Auto | inference | |
| Onboard Devices Configuration: LED lighting in sleep and soft off | Stealth Mode or Aura Off, to taste | inference | |
| Thunderbolt Configuration: Discrete Thunderbolt Support | Disabled | inference | No card installed |

### Monitor

| Setting | Value | Evidence | Note |
|---|---|---|---|
| Q-Fan Configuration: AIO Pump Profile | Full Speed | vendor-documented | Board default; iCUE does the control |
| Q-Fan Configuration: AIO Pump Speed Low Limit | Any value other than Ignore (for example 600 RPM) | inference | Pump reads about 3075 RPM, so this is a stall alarm |
| Q-Fan Configuration: CPU Fan Profile | Full Speed if the device draws power from that header | inference | Avoids two controllers fighting |
| Q-Fan Configuration: CPU Fan Speed Low Limit | 200 RPM; Ignore only if iCUE stops that fan | community consensus | |
| Q-Fan Tuning | Do not run | inference | |

### Boot

| Setting | Value | Evidence | Note |
|---|---|---|---|
| CSM: Launch CSM | Disabled | vendor-documented | Required for Resizable BAR |
| Secure Boot: OS Type | Windows UEFI mode | vendor-documented | Have the BitLocker recovery key first |
| Secure Boot: Secure Boot Mode | Standard | vendor-documented | Custom only for the key reinstall procedure |
| Boot Configuration: Fast Boot | Disabled | inference | Separate from MRC Fast Boot |
| Boot Configuration: Post Delay Time | 3 sec | inference | Easier entry to setup |
| Boot Configuration: Wait For 'F1' If Error | Enabled | inference | Disable only for unattended restarts, after the fan limits are set |
| Boot Option #1 | Windows Boot Manager on the 990 PRO | inference | A reset can reorder entries |

### Tool

| Setting | Value | Evidence | Note |
|---|---|---|---|
| ASUS Armoury Crate: Download & Install ARMOURY CRATE app | Disabled | vendor-documented | ASUS states the default is Enabled |
| MyASUS: Download & Install MyASUS service & app (if shown) | Disabled | inference | |
| BIOS profile save (if the tab offers one) | Save after each passing stage | inference | Not covered by the sources read |

## What to check in Windows afterwards

| Check | Where | Expected |
|---|---|---|
| Microcode revision | HWiNFO64 | 0x12F or later; most likely 0x133 or 0x137 |
| Memory speed and timings | Task Manager or HWiNFO64 | 6000 MT/s, 36-46-46-116 |
| Memory voltages | HWiNFO64 | Close to the values entered; readbacks can sit slightly off |
| CPU under a Cinebench multi-core loop | HWiNFO64 | Package temperature under about 90 °C; load voltage roughly 1.15 to 1.30 V |
| DIMM temperature during tests | HWiNFO64 or iCUE, not both at once | About 50 °C or less as a working target |
| Hardware errors | Event Viewer, System log, source WHEA-Logger | None. Event 17 points at a PCIe link, processor events at the CPU |
| Secure Boot | msinfo32 | Secure Boot State: On |
| TPM | tpm.msc | TPM present and enabled |
| 2023 Secure Boot certificates | PowerShell check from ASUS FAQ 1056845 | True for "Windows UEFI CA 2023" and "Microsoft Corporation KEK 2K CA 2023" (the FAQ misspells the second name) |
| Resizable BAR on the RTX 3090 | NVIDIA Control Panel, Help, System Information | Yes; if No, the card needs its maker's firmware update |
| Both graphics cards | Device Manager | Both present without warnings |
| 990 PRO firmware | Samsung Magician | 1B2QJXD7 or later |
| System files | `sfc /scannow` | No corruption found |
| WSL2 or Docker | Start them | Start normally |
| Stick label | Version code on the DIMM | 5.53.xx expected for Hynix chips |

The 990 PRO check reflects a confirmed early firmware fault fixed in version 1B2QJXD7 ([Tom's Hardware](https://www.tomshardware.com/news/samsung-990-pro-firmware-update-released-ssd-health)); users have reported a slowdown on 2 TB drives after the later 7B2QJXD7 build ([Samsung community thread](https://us.community.samsung.com/t5/Monitors-and-Memory/Samsung-990-PRO-2TB-Performance-Degradation-After-7B2QJXD7/td-p/3391351)), so a healthy drive on a fixed version needs no update. If the wired network drops out, the known mitigation for Intel's 2.5 Gb controller is a current Intel driver and, failing that, turning off Energy Efficient Ethernet in the adapter's properties ([Intel community thread](https://community.intel.com/t5/Ethernet-Products/Intel-Communication-Intel-Ethernet-Controller-I226-Series-Random/m-p/1453228)).

## Conclusion

The unresolved question in this PC was never which memory speed is fastest. It is why a two-stick kit failed at 6400 on a board where four-stick owners settle at that speed. The new CPU, the stock baseline and manual memory-controller voltages each test one of the candidate causes, and the order of the plan is what turns a pass or a fail into information. A clean stage 1 and 2 followed by a failure at 6000 would point at the sticks or at heat; a pass at 6400 that the old CPU could not manage would point back at the old chip or at the voltages Auto gave it.

The measurable prize is small enough to decide the matter in advance. About 1% separates 6000 from 6400 in the best case, and Intel's guarantee ends at 5600. A system that passes the full plan at 6000 on Intel's default profile, with its temperature under control, is at the point where further tuning adds risk faster than it adds speed. The settings most worth revisiting later are the CPU power limit and, once the load voltage has been measured, the SVID choice. The memory speed is not one of them.
