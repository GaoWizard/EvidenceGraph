# Error Audit Sample

This is a deterministic 100-case audit sample from OIE2016-200 API outputs. The labels are heuristic pre-labels and should be manually verified before a camera-ready claim.

| Error type | Count | Share |
|---|---:|---:|
| boundary error | 5 | 0.05 |
| relation normalization error | 0 | 0.00 |
| LLM hallucination | 42 | 0.42 |
| over-abstention | 53 | 0.53 |
| KG conflict | 0 | 0.00 |

## Cases

1. **LLM hallucination** `oie2016-162` sim=0.0 decision=accept
   - Triple: (bond-equivalent yield; is; 8.04%)
   - Text: The discount rate on three - month Treasury bills rose slightly from the average rate at Monday 's auction to 7.79 % for a bond - equivalent yield of 8.04 % .
2. **over-abstention** `oie2016-41` sim=0.711 decision=correct
   - Triple: (Mr. Azoff; develop; musical acts for a new record label)
   - Text: Among other things , they said , Mr. Azoff would develop musical acts for a new record label .
3. **over-abstention** `oie2016-15` sim=0.667 decision=reject
   - Triple: (For the record Jeffrey Kaufman an attorney for Fireman's Fund; said; he was rattled both literally)
   - Text: For the record , Jeffrey Kaufman , an attorney for Fireman 's Fund , said he was `` rattled -- both literally and figuratively . ''
4. **LLM hallucination** `oie2016-136` sim=0.0 decision=accept
   - Triple: (room charges; are; lower)
   - Text: Because patients require less attention from nurses and other staff , room charges are lower -- about $ 100 less per day than a regular room at the Vermont hospital .
5. **LLM hallucination** `oie2016-11` sim=0.067 decision=accept
   - Triple: (THE CHIEF NURSING officer; can_be_responsible_for; more than 1,000 employees)
   - Text: THE CHIEF NURSING officer can be responsible for more than 1,000 employees and at least one - third of a hospital 's budget ; a head nurse typically oversees up to 80 employees and $ 8 million .
6. **LLM hallucination** `oie2016-171` sim=0.3 decision=accept
   - Triple: (a Red Cross executive; according_to; viewers pledged over $400,000)
   - Text: Within two hours , viewers pledged over $ 400,000 , according to a Red Cross executive .
7. **boundary error** `oie2016-144` sim=0.413 decision=accept
   - Triple: (Since the real estate unit also includes debt; imputed; value of the real estate itself is close to 3 billion)
   - Text: Since the real estate unit also includes debt , the imputed value of the real estate itself is close to $ 3 billion .
8. **over-abstention** `oie2016-135` sim=0.587 decision=reject
   - Triple: (Few people in; advertising; business have raised as many hackles as Alvin A Achenbaum)
   - Text: Few people in the advertising business have raised as many hackles as Alvin A. Achenbaum .
9. **over-abstention** `oie2016-114` sim=0.508 decision=reject
   - Triple: (Avery Inc said it completed the sale of Uniroyal Chemical; holding; Co to a group led by management of Uniroyal Chemical Co the unit's main business)
   - Text: Avery Inc. said it completed the sale of Uniroyal Chemical Holding Co. to a group led by management of Uniroyal Chemical Co. , the unit 's main business .
10. **over-abstention** `oie2016-18` sim=0.575 decision=reject
   - Triple: (Samuel Zell's Itel; owning; in a favored phrase of Wall Street to quickly maximize values)
   - Text: With real estate experts Olympia & York and Samuel Zell 's Itel owning close to 40 % of Santa Fe 's stock , management was under pressure -- in a favored phrase of Wall Street -- to quickly `` maximize values . ''
11. **LLM hallucination** `oie2016-113` sim=0.4 decision=accept
   - Triple: (The Second Section index; was_down; 21.44 points)
   - Text: The Second Section index , which fell 36.87 points Friday , was down 21.44 points , or 0.59 % , to close at 3636.06 .
12. **LLM hallucination** `oie2016-53` sim=0.362 decision=accept
   - Triple: (will; reach; one million vehicles this year)
   - Text: With companies such as Honda Motor Co. , Toyota Motor Corp. and Nissan Motor Co. running so - called transplant auto operations , Japanese auto production in the U.S. will reach one million vehicles this year .
13. **over-abstention** `oie2016-27` sim=0.726 decision=reject
   - Triple: (Standard Poor's 500 Stock Index; climbed; 5.29 to 340.36 the Dow Jones Equity Market Index added 4.70 to 318.79)
   - Text: Standard & Poor 's 500 - Stock Index climbed 5.29 to 340.36 , the Dow Jones Equity Market Index added 4.70 to 318.79 and the New York Stock Exchange Composite Index climbed 2.65 to
14. **over-abstention** `oie2016-3` sim=0.556 decision=abstain
   - Triple: (latest 10 year notes; ended; on Friday)
   - Text: The latest 10 - year notes ended at about 100 16\/32 to yield 7.90 % , compared with 100 11\/32 to yield 7.93 % on Friday .
15. **over-abstention** `oie2016-124` sim=0.606 decision=abstain
   - Triple: (state judge; postponed; for the 33 % of Telerate it does n't already own)
   - Text: A state judge postponed a decision on a move by holders of Telerate Inc. to block the tender offer of Dow Jones & Co. for the 33 % of Telerate it does n't already own .
16. **LLM hallucination** `oie2016-150` sim=0.4 decision=accept
   - Triple: (most analysts; consider; a feat...impossible with so many candidates running)
   - Text: To avoid a runoff , one candidate would have to win 50 % of the vote -- a feat that most analysts consider impossible with so many candidates running .
17. **over-abstention** `oie2016-167` sim=0.6 decision=abstain
   - Triple: (he's; made; Pinkerton's profitable again)
   - Text: Mr. Wathen , who says Pinkerton 's had a loss of nearly $ 8 million in 1987 under American Brands , boasts that he 's made Pinkerton 's profitable again .
18. **over-abstention** `oie2016-171` sim=0.943 decision=reject
   - Triple: (Within two hours, viewers pledged over $ 400,000; according_to; Red Cross executive)
   - Text: Within two hours , viewers pledged over $ 400,000 , according to a Red Cross executive .
19. **over-abstention** `oie2016-179` sim=0.543 decision=reject
   - Triple: (senior subordinated debentures maturing in 2004; targeted_to; offered at a yield of between 12 5 8 % to 12 3 4 %)
   - Text: The senior subordinated debentures maturing in 2004 are targeted to be offered at a yield of between 12 5\/8 % to 12 3\/4 % .
20. **over-abstention** `oie2016-67` sim=0.718 decision=correct
   - Triple: (wheat futures contracts; price_dropped; slightly)
   - Text: The prices of most corn , soybean and wheat futures contracts dropped slightly as farmers in the Midwest continued to rebuild stockpiles that were depleted by the 1988 drought .
21. **boundary error** `oie2016-153` sim=0.1 decision=accept
   - Triple: (market too; is_dominated_by; giant International Business Machines Corp)
   - Text: The U.S. market , too , is dominated by a giant , International Business Machines Corp .
22. **over-abstention** `oie2016-157` sim=0.533 decision=abstain
   - Triple: (Considered as a whole Mr Lane; said; at least as effective if not more so for investors following transactions)
   - Text: Considered as a whole , Mr. Lane said , the filings required under the proposed rules `` will be at least as effective , if not more so , for investors following transactions . ''
23. **LLM hallucination** `oie2016-56` sim=0.267 decision=accept
   - Triple: (a merger agreement; reached; Sept.)
   - Text: Under a merger agreement reached Sept. 14 , the UAL board agreed to reimburse certain of the buy - out group 's expenses out of company funds even if the transaction was n't completed , provided the group did n't breach the agreement .
24. **LLM hallucination** `oie2016-34` sim=0.051 decision=accept
   - Triple: (Georgia-Pacific's bid; indicates_direction_of; the takeover game)
   - Text: Takeover stock traders noted that with the junk - bond market in disarray , Georgia - Pacific 's bid is an indication of where the takeover game is headed : namely , industrial companies can continue bidding for one another , but financial buyers such as leveraged buy - out firms will be at a disadvantage in obtaining financing .
25. **LLM hallucination** `oie2016-67` sim=0.34 decision=accept
   - Triple: (farmers in the Midwest; continued_to_rebuild; stockpiles that were depleted by the 1988 drought)
   - Text: The prices of most corn , soybean and wheat futures contracts dropped slightly as farmers in the Midwest continued to rebuild stockpiles that were depleted by the 1988 drought .
26. **boundary error** `oie2016-74` sim=0.32 decision=correct
   - Triple: (requires them to; make; movies exclusively at the Warner Bros)
   - Text: Warner has a five - year exclusive contract with Mr. Guber and Mr. Peters that requires them to make movies exclusively at the Warner Bros. studio .
27. **over-abstention** `oie2016-196` sim=0.893 decision=reject
   - Triple: (Edison Brothers Stores Inc; said; from Foxmoor Specialty Stores Corp a unit of Dylex Ltd of Toronto)
   - Text: Edison Brothers Stores Inc. said it agreed to buy 229 Foxmoor women 's apparel stores from Foxmoor Specialty Stores Corp. , a unit of Dylex Ltd. of Toronto .
28. **over-abstention** `oie2016-192` sim=0.7 decision=abstain
   - Triple: (Between flashes certain areas in subjects brains; are_jolted_with; magnetic stimulator)
   - Text: Between flashes , certain areas in subjects ' brains are jolted with a magnetic stimulator .
29. **LLM hallucination** `oie2016-62` sim=0.4 decision=accept
   - Triple: (the basket product; supported_by; some big brokerage firms)
   - Text: The basket product , while it has got off to a slow start , is being supported by some big brokerage firms -- another member of Mr. Phelan 's splintered constituency .
30. **over-abstention** `oie2016-75` sim=0.6 decision=reject
   - Triple: (Nissan; expects; in 1989 will leave it far below its position at the beginning of the decade)
   - Text: Strong sales so far this year are certain to turn the tide , but even the 25 % market share that Nissan expects in 1989 will leave it far below its position at the beginning of the decade .
31. **LLM hallucination** `oie2016-191` sim=0.373 decision=accept
   - Triple: (8.3 million shares; were_traded; 6.5 million of which were traded by midday)
   - Text: It was the most active of the 100 - share index at 8.3 million shares , 6.5 million of which were traded by midday .
32. **boundary error** `oie2016-179` sim=0.442 decision=accept
   - Triple: (senior subordinated debentures maturing in 2004; targeted_yield_range; 12 5/8% to 12 3/4%)
   - Text: The senior subordinated debentures maturing in 2004 are targeted to be offered at a yield of between 12 5\/8 % to 12 3\/4 % .
33. **over-abstention** `oie2016-81` sim=0.749 decision=reject
   - Triple: (share price; languishing; at about 400 pence before Ford's Sept)
   - Text: The share price was languishing at about 400 pence before Ford 's Sept. 19 announcement of its interest in a minority stake .
34. **LLM hallucination** `oie2016-131` sim=0.4 decision=accept
   - Triple: (the Soviet leader; steady_accumulation_of; personal power)
   - Text: Yet the Soviet leader 's readiness to embark on foreign visits and steady accumulation of personal power , particularly since the last Politburo reshuffle on Sept. 30 , do not suggest that Mr. Gorbachev is on the verge of being toppled ; nor does he look likely to reverse the powers of perestroika .
35. **LLM hallucination** `oie2016-103` sim=0.256 decision=accept
   - Triple: (Keeping the Japanese happy; will_be; one of the most important tasks facing conservative leader Ernesto Ruffo)
   - Text: Keeping the Japanese happy will be one of the most important tasks facing conservative leader Ernesto Ruffo when he takes office Nov. 1 , as the first opposition governor in Mexico 's modern history .
36. **over-abstention** `oie2016-152` sim=0.547 decision=reject
   - Triple: (For the past five years unions have n't; managed_to; win wage increases as large as those granted to nonunion workers)
   - Text: For the past five years , unions have n't managed to win wage increases as large as those granted to nonunion workers .
37. **LLM hallucination** `oie2016-88` sim=0.32 decision=accept
   - Triple: (they; banned_from; carrying out surgery)
   - Text: Medical cooperatives , among the most successful in the U.S.S.R. , are banned from providing general - practitioner services ( their main source of income ) , carrying out surgery , and treating cancer patients , drug addicts and pregnant women .
38. **over-abstention** `oie2016-79` sim=0.738 decision=reject
   - Triple: (of people; said; they exercise regularly, up from 73 % in 1981)
   - Text: A surprising 78 % of people said they exercise regularly , up from 73 % in 1981 .
39. **LLM hallucination** `oie2016-2` sim=0.489 decision=accept
   - Triple: (Mrs. Marcos and Ferdinand Marcos; charged_with; racketeering)
   - Text: In 1988 , a year and a half after Mrs. Marcos and her late husband , Ferdinand Marcos , the ousted president of the Philippines , fled the Philippines for Hawaii , they were charged with racketeering , conspiracy , obstruction of justice and mail fraud in a scheme in which they allegedly embezzled more than $ 100 million from their homeland .
40. **over-abstention** `oie2016-123` sim=0.673 decision=reject
   - Triple: (specialist is an exchange member; designated_to; maintain a fair)
   - Text: A specialist is an exchange member designated to maintain a fair and orderly market in a specified stock .
41. **over-abstention** `oie2016-17` sim=0.805 decision=reject
   - Triple: (With more than 15 million exercise bikes; sold; in the past five years he adds a lot of garages basements)
   - Text: With more than 15 million exercise bikes sold in the past five years , he adds , `` a lot of garages , basements and attics must be populated with them . ''
42. **over-abstention** `oie2016-79` sim=0.81 decision=correct
   - Triple: (surprising 78 % of people; said; they exercise regularly up from 73 %)
   - Text: A surprising 78 % of people said they exercise regularly , up from 73 % in 1981 .
43. **over-abstention** `oie2016-132` sim=0.7 decision=abstain
   - Triple: (last time IBM; tapped; corporate debt market was)
   - Text: The last time IBM tapped the corporate debt market was in April 1988 , when it offered $ 500 million of debt securities .
44. **over-abstention** `oie2016-116` sim=0.533 decision=reject
   - Triple: (Mr Packer has since; sold; stake Courtaulds is moving to keep its institutional shareholders happy)
   - Text: Though Mr. Packer has since sold his stake , Courtaulds is moving to keep its institutional shareholders happy .
45. **over-abstention** `oie2016-116` sim=0.589 decision=reject
   - Triple: (Mr Packer has since sold his stake Courtaulds; moving_to; institutional shareholders happy)
   - Text: Though Mr. Packer has since sold his stake , Courtaulds is moving to keep its institutional shareholders happy .
46. **LLM hallucination** `oie2016-141` sim=0.0 decision=accept
   - Triple: (he; got_rid_of; low - margin businesses)
   - Text: And he got rid of low - margin businesses that just were n't making money for the company .
47. **LLM hallucination** `oie2016-111` sim=0.36 decision=accept
   - Triple: (his factories in Japan and Korea; kept; the money flowing westward)
   - Text: Only his factories in Japan and Korea , employing his followers at subsistence wages and producing everything from rifles to ginseng to expensive marble vases , kept the money flowing westward .
48. **LLM hallucination** `oie2016-46` sim=0.498 decision=accept
   - Triple: (most yields on short-term jumbo CDs; move_opposite_to; treasury bill yields)
   - Text: Most yields on short - term jumbo CDs , those with denominations over $ 90,000 , also moved in the opposite direction of Treasury bill yields .
49. **LLM hallucination** `oie2016-144` sim=0.16 decision=accept
   - Triple: (the imputed value of the real estate itself; is_close_to; $3 billion)
   - Text: Since the real estate unit also includes debt , the imputed value of the real estate itself is close to $ 3 billion .
50. **over-abstention** `oie2016-53` sim=0.635 decision=reject
   - Triple: (Nissan Motor Co; running; so called transplant auto operations Japanese auto production in the U S)
   - Text: With companies such as Honda Motor Co. , Toyota Motor Corp. and Nissan Motor Co. running so - called transplant auto operations , Japanese auto production in the U.S. will reach one million vehicles this year .
51. **over-abstention** `oie2016-157` sim=0.8 decision=abstain
   - Triple: (Considered as a whole Mr Lane; said; filings required under the proposed rules will be at least as effective)
   - Text: Considered as a whole , Mr. Lane said , the filings required under the proposed rules `` will be at least as effective , if not more so , for investors following transactions . ''
52. **LLM hallucination** `oie2016-148` sim=0.457 decision=accept
   - Triple: (mortgage securities; says; it will more than double its purchases this year)
   - Text: Industrial Bank of Japan , which claims to be the biggest Japanese buyer of U.S. mortgage securities , says it will more than double its purchases this year , to an amount one official puts at several billion dollars .
53. **over-abstention** `oie2016-83` sim=0.72 decision=abstain
   - Triple: (for database analysis; according_to; Lotus)
   - Text: In the U.S. , more than half the PC software sold is either for spreadsheets or for database analysis , according to Lotus .
54. **over-abstention** `oie2016-155` sim=0.829 decision=reject
   - Triple: (Student job postings at Boston University slip 10 % this year; following; in 1988)
   - Text: Student job postings at Boston University slip 10 % this year following a 10 % drop in 1988 .
55. **over-abstention** `oie2016-90` sim=0.52 decision=reject
   - Triple: (Heathrow authorities have; watching; for some time the Gauguin may be lost)
   - Text: Although Heathrow authorities have been watching a group of allegedly crooked baggage handlers for some time , the Gauguin may be `` lost . ''
56. **over-abstention** `oie2016-5` sim=0.6 decision=abstain
   - Triple: (complex the Landmark Tower will be Japan's tallest; building; in 1993)
   - Text: The centerpiece of that complex , the Landmark Tower , will be Japan 's tallest building when it is completed in 1993 .
57. **LLM hallucination** `oie2016-111` sim=0.1 decision=accept
   - Triple: (his factories in Japan and Korea; employing; his followers at subsistence wages)
   - Text: Only his factories in Japan and Korea , employing his followers at subsistence wages and producing everything from rifles to ginseng to expensive marble vases , kept the money flowing westward .
58. **over-abstention** `oie2016-135` sim=0.903 decision=reject
   - Triple: (Few people in the advertising business have; raised_as; many hackles as Alvin A Achenbaum)
   - Text: Few people in the advertising business have raised as many hackles as Alvin A. Achenbaum .
59. **over-abstention** `oie2016-80` sim=0.8 decision=reject
   - Triple: (Mrs Marcos's trial; expected_to; in March)
   - Text: Mrs. Marcos 's trial is expected to begin in March .
60. **LLM hallucination** `oie2016-37` sim=0.2 decision=accept
   - Triple: (one real-life PC; sits; amid the two dozen bureaucrats and secretaries)
   - Text: But amid the two dozen bureaucrats and secretaries sits only one real - life PC .
61. **LLM hallucination** `oie2016-146` sim=0.42 decision=accept
   - Triple: (the windshield adhesive; improperly_applied_to; some cars)
   - Text: Ford Motor Co. said it is recalling about 3,600 of its 1990 - model Escorts because the windshield adhesive was improperly applied to some cars .
62. **over-abstention** `oie2016-12` sim=0.72 decision=abstain
   - Triple: (yesterday Mr Carpenter; said; big institutional investors)
   - Text: But yesterday , Mr. Carpenter said big institutional investors , which he would n't identify , `` told us they would n't do business with firms '' that continued to do index arbitrage for their own accounts .
63. **over-abstention** `oie2016-168` sim=0.533 decision=abstain
   - Triple: (Separately the Senate last week passed a bill; permitting; execution of terrorists)
   - Text: ( Separately , the Senate last week passed a bill permitting execution of terrorists who kill Americans abroad . )
64. **LLM hallucination** `oie2016-88` sim=0.304 decision=accept
   - Triple: (they; banned_from; treating cancer patients)
   - Text: Medical cooperatives , among the most successful in the U.S.S.R. , are banned from providing general - practitioner services ( their main source of income ) , carrying out surgery , and treating cancer patients , drug addicts and pregnant women .
65. **over-abstention** `oie2016-67` sim=0.606 decision=abstain
   - Triple: (wheat futures contracts dropped slightly as farmers in the Midwest; continued_to; rebuild stockpiles)
   - Text: The prices of most corn , soybean and wheat futures contracts dropped slightly as farmers in the Midwest continued to rebuild stockpiles that were depleted by the 1988 drought .
66. **over-abstention** `oie2016-102` sim=0.835 decision=correct
   - Triple: (Panhandle Eastern Corp.; applied_for_permission_to_build_pipeline; 352-mile, $273 million pipeline system from Pittsburg County, Okla. to Independence, Miss.)
   - Text: Panhandle Eastern Corp. said it applied , on behalf of two of its subsidiaries , to the Federal Energy Regulatory Commission for permission to build a 352 - mile , $ 273 million pipeline system from Pittsburg County , Okla. , to Independence , Miss .
67. **over-abstention** `oie2016-144` sim=0.524 decision=reject
   - Triple: (Since the real estate unit also; includes; debt the imputed value of the real estate itself is close to 3 billion)
   - Text: Since the real estate unit also includes debt , the imputed value of the real estate itself is close to $ 3 billion .
68. **over-abstention** `oie2016-17` sim=0.569 decision=abstain
   - Triple: (With more than 15 million exercise bikes; sold; with them)
   - Text: With more than 15 million exercise bikes sold in the past five years , he adds , `` a lot of garages , basements and attics must be populated with them . ''
69. **over-abstention** `oie2016-38` sim=0.744 decision=reject
   - Triple: (Mr Ridley's decision fires; starting; pistol for perhaps a costly contest between the world's auto giants for Britain's leading luxury car maker)
   - Text: Mr. Ridley 's decision fires the starting pistol for perhaps a costly contest between the world 's auto giants for Britain 's leading luxury - car maker .
70. **LLM hallucination** `oie2016-18` sim=0.16 decision=accept
   - Triple: (management; was_under_pressure; to quickly `` maximize values '')
   - Text: With real estate experts Olympia & York and Samuel Zell 's Itel owning close to 40 % of Santa Fe 's stock , management was under pressure -- in a favored phrase of Wall Street -- to quickly `` maximize values . ''
71. **over-abstention** `oie2016-164` sim=0.5 decision=abstain
   - Triple: (He; to_raise; cash)
   - Text: He sold them well below market value to raise cash `` to pay off mounting credit - card debts , '' incurred to buy presents for his girlfriend , his attorney , Philip Russell , told IFAR .
72. **over-abstention** `oie2016-171` sim=0.533 decision=reject
   - Triple: (Within two hours viewers; pledged_over; 400 000 according to a Red Cross executive)
   - Text: Within two hours , viewers pledged over $ 400,000 , according to a Red Cross executive .
73. **LLM hallucination** `oie2016-79` sim=0.4 decision=accept
   - Triple: (78 % of people; been_compared; 73 % in 1981)
   - Text: A surprising 78 % of people said they exercise regularly , up from 73 % in 1981 .
74. **over-abstention** `oie2016-84` sim=0.891 decision=abstain
   - Triple: (Labor costs; climbing; in the health care industry than in other industries)
   - Text: Labor costs are climbing at a far more rapid pace in the health care industry than in other industries .
75. **LLM hallucination** `oie2016-88` sim=0.304 decision=accept
   - Triple: (they; banned_from; treating pregnant women)
   - Text: Medical cooperatives , among the most successful in the U.S.S.R. , are banned from providing general - practitioner services ( their main source of income ) , carrying out surgery , and treating cancer patients , drug addicts and pregnant women .
76. **LLM hallucination** `oie2016-83` sim=0.406 decision=accept
   - Triple: (more than half the PC software sold; is_either_for; database analysis)
   - Text: In the U.S. , more than half the PC software sold is either for spreadsheets or for database analysis , according to Lotus .
77. **LLM hallucination** `oie2016-31` sim=0.4 decision=accept
   - Triple: (mountain-bike business; began; in 1987)
   - Text: At Giant Bicycle Inc. , Rancho Dominguez , Calif. , sales have tripled since the company entered the U.S. mountain - bike business in 1987 .
78. **LLM hallucination** `oie2016-136` sim=0.0 decision=accept
   - Triple: (room charges; lower_than; regular room at the Vermont hospital by about $100 per day)
   - Text: Because patients require less attention from nurses and other staff , room charges are lower -- about $ 100 less per day than a regular room at the Vermont hospital .
79. **LLM hallucination** `oie2016-153` sim=0.1 decision=accept
   - Triple: (market; is_dominated_by; a giant, International Business Machines Corp.)
   - Text: The U.S. market , too , is dominated by a giant , International Business Machines Corp .
80. **over-abstention** `oie2016-64` sim=0.5 decision=reject
   - Triple: (they; need_to_belong_to; a health club)
   - Text: But fully 90 % of those polled felt they did n't need to belong to a health club .
81. **over-abstention** `oie2016-160` sim=0.608 decision=reject
   - Triple: (dollar; showing; in the U)
   - Text: Second , the dollar is showing persistent strength despite a slowdown in the U.S. economy shown by economic indicators .
82. **LLM hallucination** `oie2016-6` sim=0.4 decision=accept
   - Triple: (Warner Communications Inc.; is_being_acquired_by; Time Warner)
   - Text: Warner Communications Inc. , which is being acquired by Time Warner , has filed a $ 1 billion breach - of - contract suit against Sony and the two producers .
83. **over-abstention** `oie2016-128` sim=0.715 decision=reject
   - Triple: (spokesman; said; in October and is in negotiations with the third bank)
   - Text: A spokesman said HealthVest has paid two of the three banks it owed interest to in October and is in negotiations with the third bank .
84. **over-abstention** `oie2016-175` sim=0.567 decision=abstain
   - Triple: (Chemical spokeswoman said the bank; has; examined its methodologies)
   - Text: The Chemical spokeswoman said the bank has examined its methodologies and internal controls .
85. **over-abstention** `oie2016-52` sim=0.6 decision=reject
   - Triple: (strongly; resisted; deeper cuts sought by the House)
   - Text: Senate Appropriations Committee Chairman Robert Byrd ( D. , W.Va . ) strongly resisted deeper cuts sought by the House .
86. **LLM hallucination** `oie2016-198` sim=0.37 decision=accept
   - Triple: (The office; may_also_be_able_to_advise; foreign and multinational clients on international law and general matters)
   - Text: The office may also be able to advise foreign and multinational clients on international law and general matters .
87. **LLM hallucination** `oie2016-159` sim=0.2 decision=accept
   - Triple: (the remaining members; have_been_desperate_for; the United States to rejoin this dreadful group)
   - Text: Ever since , the remaining members have been desperate for the United States to rejoin this dreadful group .
88. **over-abstention** `oie2016-106` sim=0.92 decision=abstain
   - Triple: (30 American Brands; had; 95.2 million shares outstanding)
   - Text: As of Sept. 30 , American Brands had 95.2 million shares outstanding .
89. **over-abstention** `oie2016-112` sim=0.802 decision=correct
   - Triple: (41 year old Mr Azoff a former rock n roll manager; is_credited_with; around MCA's once moribund music division in his six years at the company)
   - Text: The 41 - year - old Mr. Azoff , a former rock 'n' roll manager , is credited with turning around MCA 's once - moribund music division in his six years at the company .
90. **over-abstention** `oie2016-123` sim=0.618 decision=reject
   - Triple: (specialist is an exchange member; designated_to; orderly market in a specified stock)
   - Text: A specialist is an exchange member designated to maintain a fair and orderly market in a specified stock .
91. **LLM hallucination** `oie2016-173` sim=0.489 decision=accept
   - Triple: (CS First Boston; has_consistently_been; one of the most aggressive firms in merchant banking)
   - Text: It said CS First Boston `` has consistently been one of the most aggressive firms in merchant banking '' and that `` a very significant portion '' of the firm 's profit in recent years has come from merchant banking - related business .
92. **LLM hallucination** `oie2016-160` sim=0.1 decision=accept
   - Triple: (economy; shown_by; economic indicators)
   - Text: Second , the dollar is showing persistent strength despite a slowdown in the U.S. economy shown by economic indicators .
93. **boundary error** `oie2016-147` sim=0.4 decision=accept
   - Triple: (two sides; discussing_business_ventures_involving; cable rights to Columbia's movies)
   - Text: The two sides are also discussing certain business ventures involving cable rights to Columbia 's movies .
94. **LLM hallucination** `oie2016-81` sim=0.0 decision=accept
   - Triple: (19; announcement_of_its_interest_in; a minority stake)
   - Text: The share price was languishing at about 400 pence before Ford 's Sept. 19 announcement of its interest in a minority stake .
95. **over-abstention** `oie2016-21` sim=0.529 decision=correct
   - Triple: (has; expanded; recently into such specialties as banking labor)
   - Text: Norris McLaughlin is a general - practice firm that has expanded recently into such specialties as banking , labor and environmental work .
96. **LLM hallucination** `oie2016-129` sim=0.0 decision=accept
   - Triple: (light tanks; are_as_light_as; 10 tons)
   - Text: The Soviets complicated the issue by offering to include light tanks , which are as light as 10 tons .
97. **over-abstention** `oie2016-86` sim=0.678 decision=abstain
   - Triple: (then Judge O'Kicki often; behaved; some say an arrogant)
   - Text: But then Judge O'Kicki often behaved like a man who would be king -- and , some say , an arrogant and abusive one .
98. **LLM hallucination** `oie2016-8` sim=0.461 decision=accept
   - Triple: (Milk sold to the nation 's dairy plants and dealers; up; 50 cents from September)
   - Text: Milk sold to the nation 's dairy plants and dealers averaged $ 14.50 for each hundred pounds , up 50 cents from September and up $ 1.50 from October 1988 , the department said .
99. **LLM hallucination** `oie2016-90` sim=0.1 decision=accept
   - Triple: (the Gauguin; may_be; lost)
   - Text: Although Heathrow authorities have been watching a group of allegedly crooked baggage handlers for some time , the Gauguin may be `` lost . ''
100. **LLM hallucination** `oie2016-160` sim=0.24 decision=accept
   - Triple: (persistent strength; despite; a slowdown in the U.S.)
   - Text: Second , the dollar is showing persistent strength despite a slowdown in the U.S. economy shown by economic indicators .
