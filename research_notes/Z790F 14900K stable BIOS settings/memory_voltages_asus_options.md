# DDR5 memory voltages and ASUS memory BIOS options: ROG STRIX Z790-F GAMING WIFI (original) + i9-14900K + 2 x 24 GB Hynix M-die-class (Corsair 48 GB, XMP ~7200)

Research date: 2026-12-19. Scope: voltage values per speed step and ASUS Ai Tweaker memory options for a stability-first daily build.

**Source-quality legend used below**
- **[PRIMARY]** = vendor document read directly (ASUS BIOS manual text, ASUS FAQ, ASUS spec page, ASUS press release, Corsair product page).
- **[COMMUNITY]** = enthusiast guide or forum post. Individual-opinion or anecdote level.
- **[SNIPPET]** = I could only see a search-result excerpt; the page itself refused the fetch (overclock.net returned HTTP 402, rog-forum / edgeup / Patreon / TechPowerUp / corsair.com returned HTTP 403). Treat exact wording and context as unverified.
- **[WEAK]** = low-quality or unattributed source; do not rely on alone.

**Important caveat on the BIOS manual:** the ASUS manual I extracted text from is "ROG STRIX Z790 Series (Intel 14th) BIOS Manual", E23863, Revised Edition V2, October 2024. It is hosted under the original Z790-E GAMING WIFI download path, but it is a series-wide manual that also describes hardware-dependent items (for example DIMM Flex) that the original Z790-F does not list in its specs. Option names below are exact as printed in that manual; whether every item appears on the original Z790-F depends on the installed BIOS version and was not verified on a real board.

---

## 1. Recommended starting values and safe daily maximums for DRAM VDD/VDDQ, CPU System Agent Voltage (VCCSA), IVR Transmitter VDDQ Voltage (TX VDDQ) and Memory Controller Voltage (VDD2/MC), per speed step

### Takeaway
No vendor (Intel, ASUS, Corsair) publishes per-speed targets or hard safe maximums for SA / TX VDDQ / MC on Raptor Lake; all numeric guidance is community-level. The community numbers converge on: DRAM VDD/VDDQ at the kit's XMP 1.40 V (daily ceiling about 1.40 to 1.45 V), SA about 1.10 to 1.25 V, TX VDDQ about 1.20 to 1.40 V, MC about 1.25 to 1.40 V, with "do not exceed" marks of roughly SA 1.40 V, TX VDDQ 1.45 V, MC 1.50 V. One well-known overclocker (Buildzoid) is on record with a much higher SA figure (1.35 V used, "up to 1.45 V is safe"), so the SA ceiling is contested.

### Cited Findings

**Exact ASUS setting names and ranges [PRIMARY]**
- `DRAM VDD Voltage`: "Power for the DRAM ICs' VDD portion", range 0.800 V to 1.435 V in 0.005 V steps, default option Auto — [ASUS ROG STRIX Z790 Series (Intel 14th) BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `DRAM VDDQ Voltage`: "Power for the DRAM ICs' VDD Data portion", range 0.800 V to 1.435 V in 0.005 V steps — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `High DRAM Voltage Mode`: "If this item is set to [Disabled], the upper range for DRAM Voltage will be 1.435V. If this item is set to [Enabled], the upper range will be 2.070V. If enabled on non-supported DRAM, the voltage will be lower than requested." Options [Auto] [Disabled] [Enabled] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `CPU System Agent Voltage`: options [Auto] [Manual Mode] [Offset Mode]; in Manual Mode the field is `CPU System Agent Voltage Override`, range 0.700 V to 1.800 V in 0.001 V steps — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- Under `Advanced Memory Voltages`: `IVR Transmitter VDDQ Voltage` ("the internal transmitter voltage for the Memory Controller", 0.700 V to 2.200 V, 0.005 V steps) and `Memory Controller Voltage` (1.000 V to 2.000 V, 0.00625 V steps). Also `MC Voltage Calculation Voltage Base`, `VDD Calculation Voltage Base`, `PMIC Voltages` [Auto] [Sync All PMICs] [By per PMIC], `SPD HUB VLDO (1.8V)`, `SPD HUB VDDIO (1.0V)` — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- A separate `Memory Controller Boot Voltage` exists ("set the Memory Controller voltage at initial bootup", 1.000 V to 2.000 V) — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)

**Community "working range" and "not recommended" marks [COMMUNITY, single author, explicitly labelled as personal opinion]**
- pakt.cc DDR5 voltage reference (author Maksim Pakhtunov, v6.03 dated 19.12.2026), Z790 rows, described by the author as "very approximate guidelines based on my personal opinion": VCCSA working OC 1.10 to 1.30 V, not recommended above 1.40 V; IVR TX VDDQ 1.20 to 1.40 V, not recommended above 1.45 V; MC / VDD2 1.25 to 1.45 V, not recommended above 1.50 V; DRAM VDD not recommended above 1.55 V — [pakt.cc DDR5 voltages](https://pakt.cc/en/ddr5/voltages/)
- Same source: SA can be reduced "only while retaining stability, down to 1.10–1.15 V" — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)
- Same source, reported as an unconfirmed observation: "sustained TX VDDQ >1.45 V coincided with cases of failed 13900K and 14900K processors", with the caveat "These are observations, not a confirmed failure threshold." — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)
- Same source: VDDQ (DIMM side) and TX VDDQ (CPU side) "do not have to be equal"; "No safe OC delta has been established." Tuning method: fix VDD, frequency and timings, then "lower VDDQ in 10–20 mV steps." — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)
- Same source: "Passing tests does not prove that an overclock is safe"; lower temperature "does not make high voltage safe." — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)
- For reference only (not transferable, much faster than this build's target): the author's own Z790 Apex Encore 2 x 24 GB DDR5-8200 profile used SA 1.22 V, TX 1.35 V, MC 1.40 V, VDD 1.49 V, VDDQ 1.44 V — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)

**Community daily ranges, LGA1700 [COMMUNITY, company blog, published 2025-04-02, updated 2026-11-30]**
- DRAM VDD/VDDQ 1.30 to 1.40 V, up to 1.45 V with airflow; "VDDQ slightly below VDD can help some kits" — [WebPCDesigns DDR5 overclocking guide](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- CPU VDD2 (IMC) 1.25 to 1.40 V, described as the main stability lever above about 7200; TX VDDQ 1.20 to 1.40 V, usually a bit below VDD2; VCCSA 1.10 to 1.25 V; VPP 1.80 to 1.90 V, rarely changed — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- Sample starting profile, DDR5-7000 on a 4-DIMM Z790 board with Hynix 2 x 16 or 2 x 32 GB: 34-42-42-68, tRFC 560, VDD/VDDQ 1.35 to 1.40 V, VDD2 1.30 to 1.35 V, VCCSA 1.15 to 1.20 V (TX VDDQ not listed) — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- Sample starting profile, DDR5-7600 on a 2-DIMM board with Hynix A-die 2 x 16 GB: 36-46-46-76, VDD/VDDQ 1.40/1.40 V, VDD2 1.35 to 1.40 V, TX VDDQ 1.30 V, VCCSA 1.20 to 1.25 V — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- Realistic daily targets for 13th/14th gen: about 6800 to 7200 on 4-DIMM boards, 7600 to 8000+ on 2-DIMM boards; Intel's official rating for 13th/14th gen is DDR5-5600 — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- "If a frequency won't train, add VDD2 in small steps (+0.02–0.05V) before raising VCCSA"; raise frequency in 200 MT/s steps; update to microcode 0x12B or newer before tuning memory on 13th/14th gen — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- Keep DDR5 under about 50 C; errors often appear past roughly 50 to 55 C — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)

**Individual data points at or near 7000 to 7200 on Z790 [COMMUNITY / SNIPPET]**
- ROG forum, Z790 Dark Hero + 14900K + 7200 XMP kit: "Finally got it stable (Memtest) after reseating the RAM and VCCSA at 1.25V and MC VDD at 1.4V." [SNIPPET] — [ROG forum thread 969213](https://rog-forum.asus.com/t5/intel-700-600-series/xmp7200mhz-not-stable-on-asus-z790-dark-hero/td-p/969213)
- overclock.net Strix/Maximus Z790 owners thread: one owner reports 7200 stable at DRAM 1.48 V with SA 1.35 V and CPU VDDQ 1.3 V; another advises setting the memory controller voltage manually because Auto "doesn't work well" [SNIPPET] — [overclock.net owners thread p.554](https://www.overclock.net/threads/official-asus-strix-maximus-z790-owners-thread.1800191/page-554)
- overclock.net Maximus Z790 tuning guide thread: "1.15V works" on a 14900KF; another poster: "1.18 seems to be the sweet spot, but some have found under 1.15v actually brought them better stability" [SNIPPET] — [overclock.net tuning guide thread p.8](https://www.overclock.net/threads/asus-maximus-z790-and-intel-i9-13900k-14900k-an-overclocking-and-tuning-guide.1801569/page-8)
- overclock.net Raptor Lake IMC thread, one user relaying consensus: TX VDDQ "safe up to 1.45v, but shouldn't need more than 1.4v usually"; VDD2 "safe up to 1.6v and maybe even more but with raptor lake it's usually not necessary to go beyond 1.5v"; single-rank RAM starts running into IMC issues around 7200 on Raptor Lake [SNIPPET] — [overclock.net Raptor Lake DDR5/DDR4 IMC discussion p.9](https://www.overclock.net/threads/raptor-lake-13th-gen-ddr5-ddr4-imc-discussion.1801474/page-9)
- Buildzoid (Actually Hardcore Overclocking) Patreon post, DDR5-7000 2 x 16 GB Hynix 16 Gb M-die, Z790 Aorus Master (Gigabyte), i9-13900K: "VDDIO / MVDD / MVDDQ: 1.35V" and "VCCSA: 1.35V // upto 1.45V is safe" [SNIPPET; different board vendor and different die density] — [Buildzoid Patreon post](https://www.patreon.com/buildzoid/posts/ddr5-7000-2x16gb-74008621); the SA figure is contradicted by the lower ranges in [pakt.cc](https://pakt.cc/en/ddr5/voltages/) (not recommended above 1.40 V) and [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide) (1.10 to 1.25 V)
- A low-quality troubleshooting article aimed specifically at "XMP crashes on i9-14900K ASUS Z790-F" suggests VDDQ about 1.40 V, VCCSA 1.25 to 1.30 V ("max 1.35 V"), VDDQ TX about 1.30 to 1.35 V; no test method and no sources given; one search summary noted it discusses Micron dies rather than Hynix [WEAK] — [laptopjudge](https://laptopjudge.com/fix-xmp-crashes-on-i9-14900k-asus-z790-f-ddr5/)

**Kit voltage [PRIMARY]**
- The Corsair 48 GB (2 x 24 GB) 7200 kits are XMP-tested at 1.40 V (see section 6) — [Corsair CMK48GX5M2B7200C36](https://www.corsair.com/se/sv/p/memory/cmk48gx5m2b7200c36/vengeance-48gb-2x24gb-ddr5-dram-7200mts-cl36-memory-kit-cmk48gx5m2b7200c36)

### Inferences

No source provides a per-step table for 2 x 24 GB Hynix M-die on a 14900K. The table below is my synthesis of the cited ranges, biased conservative, for use as **starting values** in a stability-first sheet. It is an inference, not a quoted recommendation; each rail must be validated by stress testing on the actual CPU, because IMC quality varies per chip.

| Speed | DRAM VDD Voltage / DRAM VDDQ Voltage | CPU System Agent Voltage (Manual Mode override) | IVR Transmitter VDDQ Voltage | Memory Controller Voltage | Basis |
|---|---|---|---|---|---|
| DDR5-6000 | 1.35 to 1.40 V / 1.35 to 1.40 V | 1.10 to 1.15 V | 1.20 to 1.25 V | 1.25 to 1.30 V | Bottom of pakt.cc and WebPCDesigns ranges; 6000 is far below this kit's rating |
| DDR5-6400 | 1.40 V / 1.35 to 1.40 V | 1.12 to 1.18 V | 1.25 V | 1.25 to 1.30 V | Same ranges, one small step up |
| DDR5-6800 | 1.40 V / 1.35 to 1.40 V | 1.15 to 1.20 V | 1.25 to 1.30 V | 1.30 to 1.35 V | WebPCDesigns 7000 4-DIMM-board example minus a little |
| DDR5-7000 | 1.40 V / 1.40 V | 1.15 to 1.20 V | 1.30 V | 1.30 to 1.35 V | WebPCDesigns 7000 4-DIMM-board example |
| DDR5-7200 | 1.40 V (up to 1.435 V) / 1.40 V | 1.18 to 1.25 V | 1.30 to 1.35 V | 1.35 to 1.40 V | ROG forum Dark Hero fix (SA 1.25, MC 1.40), overclock.net SA 1.15 to 1.18 reports, WebPCDesigns 7600 example |

- Suggested conservative daily ceilings for this build (tighter than the community "not recommended" marks): DRAM VDD/VDDQ at or below 1.435 V (this is also the ASUS limit with `High DRAM Voltage Mode` left Disabled/Auto, so leaving that option off enforces it); SA at or below 1.25 V (hard stop 1.30 V); TX VDDQ at or below 1.35 V (hard stop 1.40 V); MC at or below 1.40 V (hard stop 1.45 V). These sit inside every cited "working" range and below every cited "not recommended" mark.
- Because the kit's own XMP voltage is 1.40 V at 7200, there is no reason to exceed 1.40 V DRAM voltage when running the same or looser timings at a lower frequency.
- The stability-first conclusion from the spread of reports is that 7200 on a 4-DIMM board such as the Z790-F sits at the edge of what the board topology and an average 14900K IMC can do, while 6400 to 6800 leaves margin. The WebPCDesigns "about 6800 to 7200 on 4-DIMM boards" statement and the forum remark that IMC issues start around 7200 support this.
- Setting the three CPU-side rails manually (rather than Auto) is advisable mainly so they are known and repeatable from boot to boot, not because higher is better.

### Gaps
- No Intel-published maximum for VCCSA, VDD2 or TX VDDQ for overclocked operation was found; all "safe" numbers are community opinion.
- No source gives measured per-speed requirements specifically for Hynix 24 Gb M-die 2 x 24 GB on a 14900K at 6000 / 6400 / 6800; the lower rows of the table are interpolated.
- I could not open the overclock.net megathreads (HTTP 402) or the Buildzoid Patreon post (HTTP 403), so those numbers are from search excerpts only and context (BIOS version, test duration) is unknown.
- The r/overclocking wiki and the GitHub "DDR5 OC guide" were not retrieved.
- I did not confirm from a teardown which IC the specific Corsair kit uses (the Tom's Hardware and TechPowerUp review pages did not return body text).

---

## 2. What ASUS sets on "Auto" with XMP enabled, whether Auto is too high or too low, and whether too much SA / TX VDDQ causes instability

### Takeaway
ASUS does not document its Auto rules for SA / TX VDDQ / MC. Owner reports put Auto SA with XMP at roughly 1.25 to 1.35 V, which is at or above the top of the ranges community guides recommend, and several owners report that manually lowering SA (to about 1.15 to 1.25 V) fixed freezes or errors. Multiple community sources agree that too much SA or TX VDDQ can cause the same symptoms as too little.

### Cited Findings
- Auto VCCSA reading about 1.345 V with XMP on, reported by a Z790 owner; another user reported XMP driving VCCSA to about 1.25 V and hard-locking the system ("SA causes lock at any XMP setting as it sets VCCSA to 1.25") [SNIPPET] — [overclock.net tuning guide thread p.8](https://www.overclock.net/threads/asus-maximus-z790-and-intel-i9-13900k-14900k-an-overclocking-and-tuning-guide.1801569/page-8); [overclock.net "14900K CPU SA voltage issue, freezing problem and solved"](https://www.overclock.net/threads/14900k-14900k-cpu-sa-voltage-issue-freezing-problem-and-solved.1808469/)
- SA on Auto observed fluctuating between 1.27 and 1.31 V in monitoring; another owner saw a set VDDQ value read lower in HWiNFO [SNIPPET] — [overclock.net Strix/Maximus Z790 owners thread](https://www.overclock.net/threads/official-asus-strix-maximus-z790-owners-thread.1800191/page-554)
- Manual lowering helped several users, but the best value varied per CPU (1.15 V, 1.18 V, 1.25 V all reported); one user noted changing VCCSA "doesn't always regain stability" [SNIPPET] — [overclock.net tuning guide thread p.8](https://www.overclock.net/threads/asus-maximus-z790-and-intel-i9-13900k-14900k-an-overclocking-and-tuning-guide.1801569/page-8)
- Owner advice to set the memory controller voltage manually because leaving it on Auto "doesn't work well" [SNIPPET] — [overclock.net owners thread p.554](https://www.overclock.net/threads/official-asus-strix-maximus-z790-owners-thread.1800191/page-554)
- Too much SA: "Too much can cause the same symptoms as too little, including noise and changed training results" (paraphrase of the page's SA section) [COMMUNITY] — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)
- Too much TX VDDQ: at excessive levels "Increasing it no longer helps or immediately worsens training", and the stable range may narrow [COMMUNITY] — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)
- Too much MC: "If a higher MC voltage does not widen the stable operating range, it only adds load." Too much DRAM VDDQ "may worsen the result." [COMMUNITY] — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)
- "More SA isn't always better"; TX VDDQ too high "can hurt stability as well" [COMMUNITY] — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- Forum remark "see if IMC voltage = 1.3 helps (too much and CPU doesn't like it)" [SNIPPET] — [overclock.net Raptor Lake IMC discussion p.9](https://www.overclock.net/threads/raptor-lake-13th-gen-ddr5-ddr4-imc-discussion.1801474/page-9)
- Auxiliary ASUS fields: leave `MC Voltage Calculation Voltage Base`, `VDD Calculation Voltage Base`, Memory Controller boot/eventual voltage, SPD Hub VLDO/VDDIO and PMIC switching frequency on Auto unless a specific boot-to-runtime problem is confirmed; DRAM VPP nominal 1.8 V, "Do not change" [COMMUNITY] — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)

### Inferences
- The reported Auto SA values (1.25 to 1.35 V) exceed the 1.10 to 1.25 V range of one guide and sit at or above the top of the other's 1.10 to 1.30 V range. For a stability-first sheet, SA should be entered manually (`CPU System Agent Voltage` = Manual Mode, then `CPU System Agent Voltage Override`), starting near 1.18 to 1.20 V at 7000 to 7200 and lower at lower speeds, then moved in 0.02 to 0.03 V steps in either direction if errors appear.
- Because both over- and under-voltage produce similar symptoms, tuning direction cannot be assumed; the sheet should tell the user to test below as well as above the starting value.
- Auto values are probably BIOS-version and speed dependent, so the owner should read the actual Auto values in BIOS (monitor column) or HWiNFO before overriding and record them.

### Gaps
- No ASUS statement of the Auto lookup table for SA / TX VDDQ / MC at each DRAM frequency was found, and no measurement specific to the original Z790-F on a current BIOS.
- No reliable report of what ASUS Auto sets for `IVR Transmitter VDDQ Voltage` and `Memory Controller Voltage` at XMP 7200 was found; only SA Auto values were reported.

---

## 3. Difference between "XMP I", "XMP II" and "XMP Tweaked" in Ai Overclock Tuner, and which is best for stability

### Takeaway
Per the ASUS BIOS manual: XMP I loads only the kit's four primary timings plus ASUS-optimized values for everything else; XMP II loads the kit's complete XMP profile as programmed by the memory maker; XMP Tweaked loads the XMP profile plus ASUS performance tweaks and is described by ASUS itself as aggressive with no stability guarantee. For a stability-first build, avoid XMP Tweaked; start from XMP I or XMP II and treat whichever passes testing as the base. Forum evidence on I versus II is mixed.

### Cited Findings
- Exact manual wording: "[XMP I] Load the DIMM's default XMP memory timings (CL, TRCD, TRP, TRAS) and other memory parameters optimized by ASUS." "[XMP II] Load the DIMM's complete default XMP profile." "[XMP Tweaked] Load XMP profile with tweaks for improved performance if config matches." [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- Other `Ai Overclock Tuner` options in the same manual: [Auto] "Loads the optimal settings for the system", [Manual], [DOCP I/II/Tweaked], [AEMP II] "Loads the memory parameters profile optimized if no DIMM profiles are detected." A separate `XMP` item selects which stored profile to use ("Each profile has its own DRAM frequency, timing and voltage") [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- ASUS FAQ: "XMP Tweaked is an overclocking profile offered by ASUS for their motherboards", designed to "push your RAM performance beyond the standard XMP profiles (XMP I and XMP II)"; "XMP Tweaked is an aggressive overclocking profile. There's no guarantee of stability."; "Not all ASUS motherboards or RAM kits will support XMP Tweaked." [PRIMARY] — [ASUS FAQ 1042256](https://www.asus.com/sg/support/FAQ/1042256)
- ROG forum thread "XMP 1,2, Tweaked": replies state the Tweaked profile is the most aggressive on latency so some CPUs and kits need further adjustment, that XMP II is the memory vendor's profile and is not validated by ASUS, and that all XMP profiles are overclocking with no assurances [SNIPPET] — [ROG forum thread 1001622](https://rog-forum.asus.com/t5/intel-700-600-series/xmp-1-2-tweaked/td-p/1001622)
- ROG forum, Z790 Dark Hero 7200 thread: a reply says "XMP II may also net better stability, as will use less optimised sub-timings." [SNIPPET] — [ROG forum thread 969213](https://rog-forum.asus.com/t5/intel-700-600-series/xmp7200mhz-not-stable-on-asus-z790-dark-hero/td-p/969213)
- Opposite anecdote: on a Maximus Z790 Formula, XMP I tested stable on each stick while XMP II produced an error on one stick [SNIPPET] — [ROG forum thread 996052](https://rog-forum.asus.com/t5/gaming-motherboards/memory-not-stable-on-maximus-z790-formula/m-p/997511)
- ASUS's performance claim for XMP Tweaked (vendor marketing, measured on Core Ultra 200S not Raptor Lake): up to 16% gaming gain and up to 27% lower latency [SNIPPET, vendor claim] — [The FPS Review summary of the ASUS claim](https://www.thefpsreview.com/2025/02/10/xmp-tweaked-memory-profiles-can-boost-gaming-performance-by-up-to-16-and-reduce-latency-by-up-to-27-for-intel-core-ultra-series-2-users-asus-says/)

### Inferences
- XMP Tweaked tightens sub-timings beyond what the memory maker tested, so it reduces margin; it is the wrong choice for a stability-first sheet.
- XMP I versus XMP II is kit- and board-dependent. XMP II is the configuration Corsair actually validated the DIMMs with (full profile), so it is the more defensible baseline; XMP I substitutes ASUS's choices for secondary/tertiary timings, which can be tighter or looser. A reasonable procedure is: XMP II first, and if it fails, compare against XMP I before changing voltages.
- Either way, once the primary timings and the three CPU-side voltages are typed in manually, the difference between I and II shrinks to the secondary/tertiary timings left on Auto.

### Gaps
- No ASUS staff statement was retrieved first-hand explaining which secondary/tertiary values XMP I changes versus XMP II on Z790.
- Whether XMP Tweaked is offered on the original Z790-F with this specific Corsair kit ("if config matches") is not confirmed.

---

## 4. DIMM Flex, DIMM Fit and DIMM Fit Pro: what they are, availability on the original Z790-F Gaming WiFi, duration, and reported benefit

### Takeaway
DIMM Flex is a temperature-driven profile switcher that depends on a hardware temperature circuit; it is listed for the Z790 refresh boards (Strix Z790-A/E/F Gaming WiFi **II**, Maximus Z790 Formula, Dark Hero, Apex Encore) and is not listed in the original Z790-F's specifications. DIMM Fit / DIMM Fit Pro is an hours-long automatic memory-parameter tuning routine introduced with ASUS's later Intel boards; the original Z790-F spec page does not list it either. Neither should be assumed present on this board; the definitive check is whether the option appears in the installed BIOS.

### Cited Findings

**DIMM Flex**
- Manual description: "DIMM Flex — Enable to configure DRAM Timings and Frequencies based on DRAM Temperature." Options [Disabled] [Enabled]. "DRAM settings will remain at Level1 at BIOS boot until the handover to OS." Sub-menu "DIMM Flex: Dynamic DRAM Temperature OC Switcher" with `DIMM Flex Presets`, `Level1 DRAM Temperature Threshold Value` (recommended 45) and `Level2 DRAM Temperature Threshold Value` (recommended 55), plus Level2/Level3 DRAM timing control [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- DIMM Flex is "a new hardware circuit included with select Asus Z790 motherboards"; supported boards listed are ROG Strix Z790-A, Z790-F and Z790-E Gaming WiFi II, ROG Maximus Z790 Apex Encore, Dark Hero and Formula; "Updating the BIOS on older ones won't let you access it" [COMMUNITY press coverage] — [HWCooling](https://www.hwcooling.net/en/asus-dimm-flex-if-fast-memory-then-managed-dynamically/)
- It monitors temperature near the memory slots and switches between three levels of settings at configurable temperature cut-offs [COMMUNITY press coverage] — [HWCooling](https://www.hwcooling.net/en/asus-dimm-flex-if-fast-memory-then-managed-dynamically/); also covered by [PC Gamer](https://www.pcgamer.com/asus-adds-new-ddr5-overclocking-option-to-z790-rog-motherboards-for-hunting-down-more-fps-and-better-stability)
- ASUS's own guide: the option is under the Ai Tweaker tab and enabling it makes AI Overclock Tuner switch to XMP Tweaked [SNIPPET, vendor] — [ASUS Edge Up DIMM Flex guide](https://edgeup.asus.com/2023/guide-how-to-use-dimm-flex-to-maximize-memory-performance-and-stability/)
- The original ROG STRIX Z790-F GAMING WIFI spec page, Memory section, lists "4 x DIMM, Max. 192GB, DDR5", speeds "7800+(OC)/7600(OC)/7400(OC)/7200(OC)/7000(OC)/6800(OC)/6600(OC)/6400(OC)/6200(OC)/6000(OC)/5800(OC)/5600/5400/5200/5000/4800", "Supports Intel Extreme Memory Profile (XMP)" and "OptiMem II". DIMM Flex, DIMM Fit and AEMP are not listed [PRIMARY] — [ROG STRIX Z790-F GAMING WIFI tech specs](https://rog.asus.com/motherboards/rog-strix/rog-strix-z790-f-gaming-wifi-model/spec/)

**DIMM Fit and DIMM Fit Pro**
- ASUS FAQ: DIMM Fit "automatically adjusts BIOS parameters based on your hardware configuration" and memory overclocking requirements "to achieve the most stable state"; the process "may take several hours"; "please do not power off" during tuning; requires XMP/EXPO/DOCP enabled first; "it is recommended to use memory listed in the official website's QVL" [PRIMARY] — [ASUS FAQ 1054249, Introduction to DIMM Fit](https://www.asus.com/support/faq/1054249/)
- Path (ASUS example uses a Z890 board): Ai Tweaker > DRAM Timing Control > DIMM Fit; choose `DIMM Fit Store` (for example Store 0), select DIMM Fit, confirm Yes; after reboot the screen shows "DIMM Fit Completed Successfully"; results are saved to the chosen store and can be removed with "Delete the current DIMM Fit Store" [PRIMARY] — [ASUS FAQ 1054249](https://www.asus.com/support/faq/1054249/)
- How to check support: look in the model's Tech Specs under Memory for "DIMM Fit"; the FAQ's only example board is the TUF GAMING Z890-PLUS WIFI [PRIMARY] — [ASUS FAQ 1054249](https://www.asus.com/support/faq/1054249/)
- DIMM Fit Pro: ASUS describes DIMM Fit as the automatic version for mainstream builders and DIMM Fit Pro as letting advanced users customize the process; the process "can take hours instead of minutes" but is automatic, and ASUS claims the iterative testing can raise signal integrity enough to make a higher frequency stable [SNIPPET, vendor marketing] — [ASUS Edge Up, DIMM Fit / DIMM Fit Pro article](https://edgeup.asus.com/2025/boost-your-memory-kits-overclocking-stability-with-dimm-fit-dimm-fit-pro-and-the-latest-asus-intel-motherboards/dimm-fit-bios/); [ASUS Edge Up 2026 Z890/B860 RAM options article](https://edgeup.asus.com/2026/heres-how-asus-intel-z890-and-b860-motherboards-give-you-flexible-options-for-selecting-and-optimizing-ram/)
- User reports: on the ROG forum, a poster in a Z790-E thread about BIOS 3107 says DIMM.Fit is worth trying (running it overnight) for boards struggling at 7200 and that "certain Z790 SKUs do support it" [SNIPPET, single anecdote] — [ROG forum thread 1147046](https://rog-forum.asus.com/t5/intel-700-600-series/z790-e-gaming-wifi-update-to-bios-3107-stability-has-dropped/td-p/1147046)
- Related BIOS caution from the same thread: several Z790 owners reported reduced memory stability after BIOS 3107 / 2107 (reports around December 2025); ASUS support reportedly said there were no known issues [SNIPPET, anecdotal] — [ROG forum thread 1147046](https://rog-forum.asus.com/t5/intel-700-600-series/z790-e-gaming-wifi-update-to-bios-3107-stability-has-dropped/td-p/1147046)

### Inferences
- The original Z790-F Gaming WiFi most likely has neither DIMM Flex (hardware absent per press coverage and not in its spec list) nor an officially listed DIMM Fit. The BIOS settings sheet should not depend on either and should say "if a DIMM Fit entry exists under Ai Tweaker > DRAM Timing Control it may be used as an optional final step; otherwise ignore".
- Even where available, DIMM Flex forces XMP Tweaked, which conflicts with the stability-first goal (see section 3). It should be left Disabled.
- DIMM Fit, where present, is the one ASUS feature explicitly aimed at stability rather than performance, but it tunes for the conditions at the time it runs and gives no documented validation standard, so its result still needs an independent stress test.
- ASUS's recommended DIMM Flex thresholds (45 C and 55 C) line up with the community statement that DDR5 errors tend to appear above roughly 50 to 55 C, which reinforces DIMM airflow as a stability measure at 7000+.

### Gaps
- I found no BIOS release note for the original ROG STRIX Z790-F GAMING WIFI that adds DIMM Fit, and could not confirm which Z790 SKUs the forum poster meant. The current latest BIOS version number for the original Z790-F was not retrieved.
- No independent test of DIMM Fit's effect on stability was found; evidence is vendor claims plus a single forum recommendation.
- The Edge Up pages returned HTTP 403, so the DIMM Fit Pro and "DIMM Flex switches to XMP Tweaked" details are from search excerpts.

---

## 5. MRC Fast Boot, MCH Full Check, memory-training options, Round Trip Latency, DLL bypass / Controller 0/1 / ODT options

### Takeaway
For a stability-first build: keep `MCH Full Check` Enabled (ASUS's own text says Enabled enhances stability), leave every item under `Memory Training Algorithms`, `Skew Control`, `RTL IOL Control` and the ODT groups on Auto, and never touch `Controller 0/1, Channel 0/1 Control` (they disable memory channels). `MRC Fast Boot` should be Disabled while changing and testing memory settings so the board fully retrains each boot, and Enabled once the configuration is proven, so the validated training result is reused.

### Cited Findings
- `MRC Fast Boot`: "Allows you to enable or disable the MRC fast boot." Options [Disabled] [Enabled]. Located under DRAM Timing Control, "Misc." group [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `MCH Full Check`: "Enable this item to enhance the system stability. Setting this item to [Disabled] may enhance the DRAM overclocking capability." Options [Auto] [Enabled] [Disabled] [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `Mem Over Clock Fail Count` [Auto] [1]-[254]; `Training Profile` "Allows you to select the DIMM training profile" [Auto] [Standard Profile] [ASUS User Profile]; `Mrc Training Loop Count` "set the exponential number of loops to run the test" [Auto] [0]-[32]; `RxDfe` [Auto] [Enabled] [Disabled]; `Dll_bwsel` "Try range of 22+ for OC" [Auto] [0]-[63] [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `Memory Training Algorithms` sub-menu: "The items in this menu allows you to enable or disable different Memory Training Algorithms." Items include Early Command Training, SenseAmp Offset Training, Read MPR Training, Receive Enable Training, Jedec Write Leveling, Write/Read Timing Centering 1D/2D, Dimm ODT Training*, DIMM RON Training*, Late Command Training, `Round Trip Latency` [Auto] [Disabled] [Enabled], Turn Around Timing Training, `VccDLL Bypass Training*` [Auto] [Disabled] [Enabled], DIMM CA ODT Training, Rank Margin Tool, `Memory Test` [Auto] [Disabled] [Enabled], DIMM SPD Alias Test. `Max RTT_WR` "cap the maximum RTT_WR in power training" [ODT OFF] [120 Ohms] [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `RTL IOL Control`: Round Trip Latency Init Value / Max Value / Offset Value Mode Sign / Offset Value per MC0~1 CHA~B, and Round Trip Latency per rank; all [Auto] or 0 to 255 [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `Skew Control` (DDRCRCOMPCTL0/1/2 Vref up/down fields, Tc Odt Control with ODT_READ_DURATION / ODT_READ_DELAY / ODT_WRITE_DURATION / ODT_WRITE_DELAY, GroupA/GroupB CA / CS / CK ODT, pull-up/pull-down output driver impedance): all default Auto [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `Controller 0, Channel 0 Control`: "Allows you to enable or disable Controller 0, Channel 0." (and likewise Channel 1) [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- `Realtime Memory Timing` (Tweaker's Paradise): when Enabled "the system will allow performing realtime memory timing changes after MRC_DONE"; default options [Disabled] [Enabled]. `SPD Write Disable`: "For security recommendations, SPD write disable bit must be set." [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- ROG forum answer on MRC Fast Boot: if CPU and RAM stability is assured, MRC Fast Boot can be activated so memory retraining is skipped; changing memory-related settings will in most cases still trigger a retrain [SNIPPET] — [ROG forum thread 980779, "MRC Fast Boot"](https://rog-forum.asus.com/t5/intel-700-600-series/mrc-fast-boot/td-p/980779)
- overclock.net thread "Need General Consensus On Settings; MRC Fast Boot & MCH Full Check": one workflow is to disable MRC Fast Boot, boot to Windows, run a stress test such as TM5 for about 15 minutes to heat the DIMMs, reboot so training happens warm, then re-enable MRC Fast Boot, said to avoid the "one day it's stable, next day it isn't" problem. A dissenting poster argues that settings which stop being stable or stop passing training "were never stable to begin with" [SNIPPET; contested] — [overclock.net thread 1807341](https://www.overclock.net/threads/need-general-consensus-on-settings-mrc-fast-boot-mch-full-check.1807341/)
- Boot-to-boot variance is real at high Gear 2 clocks: an Igor's Lab DDR5 review reports stability at high RAM clocks "partly varies from boot to boot" [SNIPPET; tested on Alder Lake-era hardware] — [Igor's Lab](https://igorslab.de/en/colourful-dawn-of-a-new-era-corsair-dominator-platinum-rgb-ddr5-5600-cl36-2x-16-gb-kit-test-with-oc-and-teardown/6)
- "Leave RTL/IOL and other training values on Auto unless you have a specific reason"; "Once stable, enable Memory Fast Boot / MRC Fast Boot" [COMMUNITY] — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- The BIOS has a built-in `MemTest86` launcher button in the menu bar ("Please save all changes made before using MemTest86") [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)

### Inferences
- Recommended stability-first states (derived from the manual text plus the community workflow): `MCH Full Check` = Enabled; `MRC Fast Boot` = Disabled during tuning and for a batch of cold-boot/restart tests, then Enabled for daily use; `Mem Over Clock Fail Count`, `Training Profile`, `Mrc Training Loop Count`, `RxDfe`, `Dll_bwsel`, all `Memory Training Algorithms` (including `Round Trip Latency` and `VccDLL Bypass Training`), `RTL IOL Control`, `Skew Control` and ODT groups = Auto; `Controller 0/1, Channel 0/1 Control` = Enabled (default); `Realtime Memory Timing` = Disabled; `Memory Test` = Auto.
- Yes, disabling MRC Fast Boot during testing matters: with it Enabled the board reuses one saved training result, so a configuration can look stable on a "lucky" training and fail later when a retrain is triggered (BIOS update, CMOS clear, fail-count retrain). Testing across several full retrains exposes marginal settings. This is the reasoning behind both camps in the forum thread; the dissent is about whether warm-training is a legitimate fix, not about whether retrain variance exists.
- Manual RTL/IOL, ODT and skew tuning is a record-chasing tool; the manual gives no guidance values and no cited guide recommends changing them for daily stability.
- "DLL bypass" in this BIOS appears only as the training step `VccDLL Bypass Training*` and the `Dll_bwsel` field; there is no standalone "DLL Bypass mode" switch in the manual text I extracted.

### Gaps
- ASUS gives no functional description of what MRC Fast Boot caches, of `Training Profile` (Standard versus ASUS User Profile), or of individual training algorithms; explanations beyond the quoted one-liners are community knowledge that I could not source first-hand.
- I could not open the overclock.net thread (HTTP 402) to attribute positions to named posters.
- The default state of `MRC Fast Boot` and `MCH Full Check` on the original Z790-F's current BIOS was not confirmed.

---

## 6. Typical Corsair 2 x 24 GB XMP timing sets at 6000 / 6400 / 7000 / 7200

### Takeaway
Confirmed from Corsair or retailer listings: 7200 = 36-46-46-116 at 1.40 V; 7000 = 36-44-44-114 at 1.40 V; 6000 CL30 = 30-36-36-76 at 1.40 V. The 6400 kit appears as 36-48-48-104 (voltage 1.4 V per a third-party listing, unverified against Corsair). These give sensible primaries for a manual step-down.

### Cited Findings
- CMK48GX5M2B7200C36 (Vengeance 48 GB 2 x 24 GB DDR5-7200): Tested Latency 36-46-46-116, Tested Speed 7200 MT/s, Tested Voltage 1.40 V, SPD speed 4800 MHz [PRIMARY, via search excerpt of the Corsair page] — [Corsair product page](https://www.corsair.com/se/sv/p/memory/cmk48gx5m2b7200c36/vengeance-48gb-2x24gb-ddr5-dram-7200mts-cl36-memory-kit-cmk48gx5m2b7200c36)
- CMP48GX5M2X7200C36 (Dominator Titanium RGB 48 GB 2 x 24 GB DDR5-7200): same 36-46-46-116 [PRIMARY, via search excerpt] — [Corsair product page](https://www.corsair.com/ww/en/p/memory/cmp48gx5m2x7200c36/dominator-titanium-rgb-2x24gb-ddr5-dram-7200mt-s-cl36-intel-xmp-memory-kit-cmp48gx5m2x7200c36); Tom's Hardware describes the profile as DDR5-7200 36-46-46-116 at 1.4 V — [Tom's Hardware review](https://www.tomshardware.com/reviews/corsair-dominator-titanium-first-edition-ddr5-7200-c36-2x24gb-review)
- Tom's Hardware's test of that Dominator Titanium kit reportedly needed DRAM voltage raised to 1.45 V in its overclocking/tuning section [SNIPPET; I could not read the article body, so it is unclear whether 1.45 V applied to stock XMP timings or to tightened timings] — [Tom's Hardware review](https://www.tomshardware.com/reviews/corsair-dominator-titanium-first-edition-ddr5-7200-c36-2x24gb-review)
- CMK48GX5M2B7000C36 (Vengeance 48 GB 2 x 24 GB DDR5-7000): Tested Latency 36-44-44-114, Tested Speed 7000 MT/s, Tested Voltage 1.40 V [PRIMARY, via search excerpt] — [Corsair product page](https://www.corsair.com/p/memory/cmk48gx5m2b7000c36/vengeance-48gb-2x24gb-ddr5-dram-7000mts-cl36-memory-kit-cmk48gx5m2b7000c36)
- A Corsair 7000 C40 2 x 24 GB kit also exists (CMH48GX5M2B7000C40, Vengeance RGB) [PRIMARY, title only; timings not retrieved] — [Corsair product page](https://www.corsair.com/ww/de/p/memory/cmh48gx5m2b7000c40/vengeance-rgb-48gb-2x24gb-ddr5-dram-7000mhz-c40-memory-kit-black-cmh48gx5m2b7000c40)
- Corsair 48 GB (2 x 24 GB) DDR5-6000 CL30: 30-36-36-76 at 1.40 V [retailer listing] — [Newegg listing](https://www.newegg.com/p/N82E16820982199)
- Corsair Vengeance 48 GB (2 x 24 GB) DDR5-6400: 36-48-48-104, listed at 1.4 V [third-party listing, unverified] — [Pangoly](https://pangoly.com/en/product/corsair-vengeance-48gb-2x24gb-ddr5-6400mhz); for comparison Corsair's 2 x 16 GB 6400 CL36 kit is 36-48-48-104 at 1.35 V [PRIMARY, different capacity] — [Corsair CMH32GX5M2B6400Z36](https://www.corsair.com/eu/en/p/memory/cmh32gx5m2b6400z36/vengeance-rgb-32gb-2x16gb-ddr5-dram-6400mt-s-cl36-memory-kit-cmh32gx5m2b6400z36)
- ASUS announced (March 2023) that its Intel 700/600 lineup "can support up to 48 GB of DDR5 RAM at 7000 MT/s" with Corsair's 2 x 24 GB kits; the ROG STRIX Z790-F GAMING WIFI required BIOS 0816 or later for these modules [PRIMARY] — [ASUS press release](https://press.asus.com/news/press-releases/asus-intel-700-600-series-motherboards)

### Inferences
- Sensible "XMP-equivalent" primaries for a manual step-down of a 7200 C36 kit (tCL-tRCD-tRP-tRAS): 7200: 36-46-46-116; 7000: 36-44-44-114; 6800: 36-44-44-110 or simply keep 36-46-46-116; 6400: 36-48-48-104 (Corsair's own, loose) or keep 36-46-46-116 or 34-44-44-104 scaled; 6000: 30-36-36-76 only if testing confirms it (that is a tighter bin sold as its own kit), otherwise 32-40-40-96 or keep the 7200 profile's timings. Keeping the 7200 profile's absolute timings at a lower frequency always loosens them in nanoseconds, which is the safe direction.
- In nanoseconds, CL36 at 7200 is 10.0 ns, CL36 at 7000 is 10.3 ns, CL36 at 6400 is 11.25 ns, CL30 at 6000 is 10.0 ns. A 7200 C36 kit therefore has demonstrated 10.0 ns CAS capability at 1.40 V; CL32 at 6400 (10.0 ns) and CL34 at 6800 (10.0 ns) ask no more of the DRAM than XMP does on tCL, though tRCD/tRP must also be scaled, not copied from tighter kits.
- ASUS's official statement for this board family with 2 x 24 GB was 7000 MT/s, not 7200; the spec page's "7200(OC)" and above are capability listings, not guarantees with a given CPU.

### Gaps
- The exact part number of the user's kit is unknown, and I did not obtain an SPD/XMP dump (Thaiphoon/HWiNFO) for any Corsair 2 x 24 GB 7200 kit, so secondary timings (tRFC, tWR, tRTP and so on) and whether a second XMP profile is stored are not documented here.
- The example timing set "34-44-44-96 at 1.45 V" was not found for any Corsair 2 x 24 GB kit.
- Corsair's own page for the 2 x 24 GB 6400 kit could not be retrieved; the 1.4 V figure is from a third-party listing.
- Whether the Corsair 7200 2 x 24 GB kit is on the original Z790-F QVL was not checked.

---

## 7. Running a 7200 XMP kit at a lower speed on ASUS: keep XMP timings and lower only DRAM Frequency, or tighten? Recommended "detuned for stability" configuration

### Takeaway
The commonly recommended, lowest-risk method is to load the XMP profile, leave its timings and DRAM voltage alone, and change only `DRAM Frequency` to the lower target; this makes every timing looser in real time. Tightening is optional, comes second, and should be done one group at a time after the detuned base passes testing.

### Cited Findings
- Advice to apply the XMP profile, keep timings and voltage, and change only DRAM Frequency (for example to 6000 or 6400) until the system is stable; the poster used the same approach to stabilize 4 x 16 GB on an ASUS board [COMMUNITY, single poster] — [Steam discussion thread](https://steamcommunity.com/discussions/forum/11/5540052310305669157)
- Z790 Maximus Extreme + 13900K owner: decreasing the XMP frequency to 6600 stopped crashes that occurred at 7200 [SNIPPET] — [overclock.net "Z790 Maximus Extreme DDR5 7200MHz Issue"](https://www.overclock.net/threads/z790-maximus-extreme-ddr5-7200mhz-issue.1802680/)
- Manual: `DRAM Frequency` "Allows you to set the memory operating frequency. The configurable options vary with the BCLK (base clock) frequency setting."; "The frequency ratios in gray are not recommended, use BCLK + ratios in white to reach your target frequency if needed." [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- Manual: `BCLK Frequency : DRAM Frequency Ratio` [Auto] [100:133] [100:100], with the note "BCLK Frequency: DRAM Frequency Ratio of 100:133 tends to overclock better and 1:2 Memory Controller: DRAM Frequency Ratio only works with even numbered DRAM Ratios and not odd numbered ratios." [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- Tightening order if desired: drop tCL by 2, then tRCD/tRP together, testing after each change; then lower tRFC toward the IC's limit, then raise tREFI; tREFI 65535 only with airflow on the sticks, about 32767 to 50000 without [COMMUNITY] — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- Suggested order from forum threads when 7200 XMP is unstable: try XMP II, then lower DRAM frequency keeping XMP timings, then adjust VCCSA and MC voltage in small steps, validating with MemTest86 / OCCT [SNIPPET] — [ROG forum thread 969213](https://rog-forum.asus.com/t5/intel-700-600-series/xmp7200mhz-not-stable-on-asus-z790-dark-hero/td-p/969213); [Steam discussion thread](https://steamcommunity.com/discussions/forum/11/5540052310305669157)

### Inferences
- Proposed "detuned for stability" configuration for the settings sheet (synthesis, not a quoted recipe):
  - `Ai Overclock Tuner` = XMP II (fallback XMP I); `XMP` = the 7200 profile.
  - `DRAM Frequency` = DDR5-6800 (first choice) or DDR5-6400 (maximum margin), chosen from the white (recommended) entries.
  - `Memory Controller : DRAM Frequency Ratio` = Auto or 1:2 (Gear 2).
  - Primary timings: leave as loaded from XMP (36-46-46-116) or enter them explicitly so they cannot change; `DRAM Command Rate` = 2N.
  - `DRAM VDD Voltage` / `DRAM VDDQ Voltage` = 1.40 V / 1.40 V (XMP values); `High DRAM Voltage Mode` = Disabled/Auto.
  - `CPU System Agent Voltage` = Manual Mode, about 1.15 to 1.20 V; `IVR Transmitter VDDQ Voltage` about 1.25 to 1.30 V; `Memory Controller Voltage` about 1.30 to 1.35 V (see section 1 table).
  - `MCH Full Check` = Enabled; `MRC Fast Boot` = Disabled while testing, Enabled after; DIMM Flex Disabled / not applicable; all training, RTL/IOL, skew and ODT items Auto.
- Ratio arithmetic from the manual's note: with 1:2 (Gear 2) only even DRAM ratios work. 6400 = 100:133 x 48 or 100:100 x 64; 6800 = 100:100 x 68 (the 100:133 route would need the odd ratio 51); 7000 = 100:100 x 70; 7200 = 100:133 x 54 or 100:100 x 72; 6000 = 100:100 x 60 (100:133 would need odd ratio 45). So 6400 and 7200 can use the 100:133 reference that ASUS says "tends to overclock better", while 6000, 6800 and 7000 use 100:100. Leaving `BCLK Frequency : DRAM Frequency Ratio` on Auto should handle this.
- Lowering frequency without tightening costs little: the kit keeps the same absolute timings, so latency in nanoseconds rises only in proportion to the clock period (about 6% from 7200 to 6800, about 12.5% to 6400).
- CPU-side voltages should be reduced along with frequency rather than left at the values Auto would pick for 7200, since the lower-speed rows need less SA / TX VDDQ / MC and excess can itself cause errors (section 2).

### Gaps
- No ASUS document describes the recommended way to underclock an XMP kit; this section rests on forum advice and reasoning from the manual.
- No controlled comparison (same hardware, 6400 versus 6800 versus 7200 error rates) was found for a 14900K on a 4-DIMM ASUS board.

---

## 8. Relevance of 2T vs 1T command rate, Gear 2 vs Gear 1, and memory "training voltages"

### Takeaway
Gear 2 is the only practical mode for DDR5 at these speeds on Raptor Lake, so leave `Memory Controller : DRAM Frequency Ratio` at Auto / 1:2. Use 2N command rate; 1N is hard to stabilize for a small gain. Boot/training voltage fields exist on ASUS but should stay Auto unless a specific cold-boot training failure is being diagnosed.

### Cited Findings
- ASUS option names: `Memory Controller : DRAM Frequency Ratio` [Auto] [1:1] [1:2] [1:4] (this is the gear setting); `DRAM Command Rate` [Auto] [1N] [2N] [3N] [N:1] with an `N to 1 ratio` sub-item [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- Kingston: Gear 2 is a 2:1 ratio used for DDR4 and DDR5 at about 3300 to 9000 MT/s, where the memory controller runs at half the memory clock [PRIMARY, memory vendor] — [Kingston, "What is Intel Gear Modes"](https://www.kingston.com/unitedkingdom/en/blog/pc-performance/what-is-intel-gear-modes)
- "DDR5 on Intel runs in Gear 2 at essentially all useful speeds"; Gear 4 is for extreme 9000+ runs and is usually slower in real work [COMMUNITY] — [WebPCDesigns](https://webpcdesigns.com/blog/ddr5-overclocking-guide)
- Command rate: a Raptor Lake forum user summarizes that 1T is hard to get stable and not worth the effort, while 2T is fine with a very small performance difference [SNIPPET, anecdotal] — [overclock.net post 29293989](https://www.overclock.net/posts/29293989); an AnandTech forum post notes many boards switch to 2T above about DDR5-6000 [SNIPPET] — [AnandTech forums](https://forums.anandtech.com/threads/help-me-understand-the-memory-subsystems-of-alderlake-ddr4-zen-3-ddr4-raptorlake-ddr5-and-zen-4-ddr5.2608337)
- Igor's Lab found command rate can have a surprisingly large effect on results, and that stability in Gear 2 at high clocks varies from boot to boot [SNIPPET; early DDR5 / Alder Lake-era test] — [Igor's Lab](https://igorslab.de/en/colourful-dawn-of-a-new-era-corsair-dominator-platinum-rgb-ddr5-5600-cl36-2x-16-gb-kit-test-with-oc-and-teardown/6)
- Training / boot voltage fields on ASUS: `Memory Controller Boot Voltage` ("set the Memory Controller voltage at initial bootup"), plus `MC Voltage Calculation Voltage Base` and `VDD Calculation Voltage Base` [PRIMARY] — [ASUS BIOS Manual E23863](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/ROG_STRIX_Z790-E_GAMING_WIFI/E23863_ROG_STRIX_Z790_Series_BIOS_Manual_Intel_14th_EM_V2_WEB.pdf)
- Guidance to leave MC/VDD Calculation Voltage Base and Memory Controller Boot/Eventual Voltage on Auto unless a specific boot-to-runtime problem is confirmed [COMMUNITY] — [pakt.cc](https://pakt.cc/en/ddr5/voltages/)

### Inferences
- For the sheet: `DRAM Command Rate` = 2N (explicitly, so Auto cannot pick 1N), gear = Auto or 1:2, boot/calculation-base voltages = Auto.
- Gear 1 is not a realistic option at 6000+ on this platform, so it is not a stability lever here; the lever is frequency.
- Explicit 2N is worth entering because some ASUS profiles (notably "Tweaked"-style ones) are the kind of place a more aggressive command rate could be applied; I have no source confirming what XMP I/II select for command rate with this kit, so this is precautionary.

### Gaps
- No source states what command rate the Corsair 7200 XMP profile or ASUS XMP I/II/Tweaked actually applies on this board.
- No first-hand source was retrieved for the commonly repeated claim that Raptor Lake Gear 1 DDR5 tops out far below 6000; the Gear 2 conclusion here rests on Kingston's range and one community guide.
