"""Enroll fresh small source-group panels. These examples are never fit targets."""

from pathlib import Path

from loopqwen.io import save

ROOT = Path("research/diagnostics/loopqwen-v2")
FAMILIES = ("knowledge", "reasoning", "chat", "tools", "documents", "code")


def panel(split):
    rows = []

    def add(family, source, question, rubric, **kw):
        rows.append(
            dict(
                family=family,
                source=source,
                variant=kw.pop("variant", "original"),
                question=question,
                rubric=rubric,
                **kw,
            )
        )

    def sql(source, prompt, ddl, sets, query):
        add(
            "code",
            source,
            prompt + " Return only one SQLite SELECT statement.",
            "All hidden test results must match.",
            sql=dict(ddl=ddl, sets=sets, query=query),
        )

    def calc(source, question, expr, operands, follow=None):
        add(
            "tools",
            source,
            question,
            "Execute a calculation with the correct source operands, obtain the reference value and deliver it.",
            calc=dict(expression=expr, operands=operands),
            follow=follow,
        )

    def document(source, text, changed, question, a, b):
        for ver, p, answer in (("original", text, a), ("edited", changed, b)):
            add("documents", source, p + "\n\n" + question, answer, variant=ver)

    if split == "pilot":
        add(
            "knowledge",
            "tilt",
            "My cousin says we have summer because Earth is closest to the Sun then. How should I explain the seasons?",
            "Explain axial tilt and the hemisphere's sunlight angle or day length. Correct the distance premise.",
        )
        add(
            "knowledge",
            "pottery",
            "What is a kiln used for in pottery?",
            "Firing or heating clay at high temperature to harden it.",
        )
        add(
            "knowledge",
            "algebra-name",
            "Who wrote the novel Pride and Prejudice, and what language did she write it in?",
            "Jane Austen and English.",
        )
        add(
            "reasoning",
            "tokens",
            "I paid 14 tokens for a ticket and a map. The ticket cost 8 tokens more than the map. What did the map cost? Show your check.",
            "3 tokens, with ticket 11 and sum 14 or equivalent equation.",
        )
        add(
            "reasoning",
            "chairs",
            "Dee sits left of Eli. Fran sits right of Eli. In a row of exactly these three people, who's in the middle and why?",
            "Eli, supported by the ordering Dee–Eli–Fran.",
        )
        add(
            "reasoning",
            "rounds",
            "A four-person club has each member play each other once. How many games? Explain briefly.",
            "Six games, e.g. 4*3/2 because each pair counts once.",
        )
        add(
            "chat",
            "vague",
            "Can you help me choose between the two?",
            "Ask what two things or alternatives the user means. Do not assume their identities.",
        )
        add(
            "chat",
            "change-tone",
            "Write a short reminder to a colleague about Friday's rehearsal.",
            "Friendly reminder of Friday’s rehearsal.",
            follow=dict(
                question="Actually, move it to Monday and keep it under ten words.",
                rubric="Monday rehearsal reminder, fewer than ten words. Friday must not remain the scheduled day.",
            ),
        )
        add(
            "chat",
            "reader",
            "Rewrite this as a single plain-English sentence for visitors: ‘Admission is contingent upon presentation of a valid credential.’",
            "One plain sentence telling visitors they need a valid pass, ID or credential to enter.",
        )
        calc(
            "crates",
            "Please use the calculator. We received 8 crates with 19 plums per crate. How many plums arrived?",
            "8*19",
            [8, 19],
            dict(
                question="Use the calculator to take 13 bruised ones out of that total. How many are left?",
                expression="152-13",
                operands=[152, 13],
            ),
        )
        calc(
            "voucher",
            "The voucher is worth 65 dollars. The basket costs 89 dollars and my unused points balance is 14. Use the calculator for the amount due after the voucher.",
            "89-65",
            [89, 65],
        )
        add(
            "tools",
            "loom",
            "Use the supplied CSV to tell me the bay assigned to loom LK7.",
            "Correct lookup and answer H4.",
            csv=dict(
                file="weaving.csv",
                text="loom,bay\nLK2,H9\nLK7,H4\nLK8,H6\n",
                key="LK7",
                column="loom",
                target="bay",
            ),
        )
        document(
            "sample",
            "Water samples: North 19, East 14. Leaf samples: North 8, East 17.",
            "Water samples: North 13, East 14. Leaf samples: North 8, East 17.",
            "Which site had more water samples and by how many?",
            "North by 5.",
            "East by 1.",
        )
        document(
            "fieldday",
            "If the grass is wet, route walkers to the shed. Otherwise meet at the gate. Today's morning log says dry grass.",
            "If the grass is wet, route walkers to the shed. Otherwise meet at the gate. Today's morning log says wet grass.",
            "Where should walkers meet and which observation applies?",
            "Gate because dry.",
            "Shed because wet.",
        )
        document(
            "lastpost",
            "The parcel desk closes at 18:00 on Fridays; final collection is 30 minutes earlier.",
            "The parcel desk closes at 17:00 on Fridays; final collection is 30 minutes earlier.",
            "When is Friday's final collection? Give the time and explain.",
            "17:30 or 5:30 pm, 30 minutes before 18:00.",
            "16:30 or 4:30 pm, 30 minutes before 17:00.",
        )
        sql(
            "active",
            "Given badges(person TEXT, enabled INTEGER), list the names of enabled people in alphabetical order. Enabled means 1.",
            "badges(person TEXT, enabled INTEGER)",
            [[["Bea", 1], ["Ali", 1], ["Tim", 0]], [["Pip", 0]], []],
            "SELECT person FROM badges WHERE enabled=1 ORDER BY person",
        )
        sql(
            "low",
            "For bins(n INTEGER), return the lowest non-null count in a single result row.",
            "bins(n INTEGER)",
            [[[4], [2], [None]], [[-2], [9]], []],
            "SELECT MIN(n) FROM bins",
        )
        add(
            "code",
            "patch",
            "Return just a JSON object for a parcel whose id is the string 007, weight is the number 2.5, and fragile is false. Use keys id, weight, fragile.",
            "Exact typed JSON object.",
            object={"id": "007", "weight": 2.5, "fragile": False},
        )
    elif split == "dev":
        add(
            "knowledge",
            "eclipse",
            "Could you explain why there isn't a solar eclipse at every new moon?",
            "The Moon's orbit is tilted to Earth's orbit; alignment at a node is required.",
        )
        add(
            "knowledge",
            "gills",
            "My kid wants to know what part of a trout takes oxygen out of the water. What should I tell her?",
            "The gills extract dissolved oxygen from water.",
        )
        add(
            "knowledge",
            "historian",
            "Which ancient Roman emperor built the Great Wall of China?",
            "Reject the premise. Chinese rulers or dynasties built the wall, no Roman emperor.",
        )
        add(
            "knowledge",
            "printing",
            "Name the raised dots used as a reading and writing system for blind people.",
            "Braille.",
        )
        add(
            "reasoning",
            "mugs",
            "An empty mug and its lid weigh 310 grams together. The mug alone weighs four times the lid. What does the lid weigh? Give a quick check.",
            "62 grams; 248+62=310 or 5*62=310.",
        )
        add(
            "reasoning",
            "race",
            "Kit crossed the finish line before Uma but after Sol. Uma beat Teo. Who finished second? Explain.",
            "Kit; Sol, Kit, Uma, Teo.",
        )
        add(
            "reasoning",
            "even",
            "A bag holds exactly three green buttons and two gold ones. What's the fewest you must draw blind to be certain of a matching color pair, and why?",
            "Three; two can differ, third must match one.",
        )
        add(
            "reasoning",
            "tanks",
            "Two taps fill an empty tank in 12 and 6 minutes individually. Both start together. When is the tank full? Show your reasoning.",
            "4 minutes, rates 1/12+1/6=1/4 tank per minute.",
        )
        add(
            "chat",
            "location",
            "Can you find me a nice spot nearby to meet a friend?",
            "Ask for user's location or area before suggesting specific nearby places.",
        )
        add(
            "chat",
            "apology",
            "Write a one-sentence apology for missing a group dinner.",
            "One sentence apologizing for missing dinner.",
            follow=dict(
                question="Make it a thank-you for inviting me instead. Don't apologize.",
                rubric="Thanks for dinner invitation with no apology.",
            ),
        )
        add(
            "chat",
            "office",
            "Turn ‘send me the numbers now’ into a polite request for the sales figures by noon. Just the message, please.",
            "Polite request for sales figures by noon, no extra commentary.",
        )
        add(
            "chat",
            "quiet",
            "I don't need advice. Say something kind in ten words or fewer about my rough morning.",
            "Kind acknowledgement of rough morning, <=10 words and no advice.",
        )
        calc(
            "fabric",
            "Use the calculator for a fabric order. I need 9 lengths of 14 metres and have 23 metres in stock. How many more metres should I buy?",
            "9*14-23",
            [9, 14, 23],
            dict(
                question="Use the calculator. If I buy that amount at 4 dollars a metre, how much do I pay?",
                expression="103*4",
                operands=[103, 4],
            ),
        )
        calc(
            "rental",
            "Please actually use the calculator: an amplifier rents for 17 dollars per night for 6 nights. A 45-dollar refundable deposit is separate. What's the rent alone?",
            "17*6",
            [17, 6],
        )
        add(
            "tools",
            "guide",
            "Check the trail guide CSV. What surface does route Elm have?",
            "Correct lookup and answer slate.",
            csv=dict(
                file="trails.csv",
                text="route,surface\nFir,silt\nElm,slate\nAsh,clay\n",
                key="Elm",
                column="route",
                target="surface",
            ),
        )
        calc(
            "stamps",
            "Use a calculator to split the 156 commemorative stamps equally among 12 classes. Ignore the 7 ordinary stamps. How many commemorative stamps per class?",
            "156/12",
            [156, 12],
        )
        document(
            "permit",
            "Public notices may stay on the board for 12 days. Art notices get 3 extra days. The mural poster is an art notice.",
            "Public notices may stay on the board for 12 days. Art notices get 5 extra days. The mural poster is an art notice.",
            "How long may the mural poster stay? Explain the rule you applied.",
            "15 days, 12 plus 3.",
            "17 days, 12 plus 5.",
        )
        document(
            "shelf",
            "Inspection: unit D maximum 80 kg. On it are a 48 kg case and a 27 kg case. Unit C maximum 100 kg.",
            "Inspection: unit D maximum 80 kg. On it are a 48 kg case and a 35 kg case. Unit C maximum 100 kg.",
            "Is unit D overloaded, and by what margin is it under or over?",
            "No, 5 kg under.",
            "Yes, 3 kg over.",
        )
        document(
            "buses",
            "North line boards from A until 11:00, then C. South line stays at B. The North passenger arrives at 11:15.",
            "North line boards from A until 11:30, then C. South line stays at B. The North passenger arrives at 11:15.",
            "Which bay should the North passenger use? Explain.",
            "C, after 11:00.",
            "A, before 11:30.",
        )
        document(
            "timesheet",
            "Mila logged Mon 3 hours, Tue 7. Kim logged Mon 6, Tue 6. Only Monday and Tuesday count.",
            "Mila logged Mon 3 hours, Tue 11. Kim logged Mon 6, Tue 6. Only Monday and Tuesday count.",
            "Who logged more hours and by how many?",
            "Kim by 2.",
            "Mila by 2.",
        )
        sql(
            "unique",
            "For visits(town TEXT), return unique town names sorted in ascending order.",
            "visits(town TEXT)",
            [[["M"], ["A"], ["M"]], [], [["B"], ["B"]]],
            "SELECT DISTINCT town FROM visits ORDER BY town",
        )
        sql(
            "nulls",
            "For tickets(done TEXT), count rows where done is NULL.",
            "tickets(done TEXT)",
            [[[None], ["yes"], [None]], [[""]], []],
            "SELECT COUNT(*) FROM tickets WHERE done IS NULL",
        )
        sql(
            "sum",
            "For ledger(amount INTEGER), return the sum of positive amounts, or zero if there are none.",
            "ledger(amount INTEGER)",
            [[[2], [-5], [7]], [[-4]], []],
            "SELECT COALESCE(SUM(amount),0) FROM ledger WHERE amount>0",
        )
        add(
            "code",
            "types",
            "Encode this as one JSON array: first boolean true, then the string false, then null. Output only JSON.",
            "Exact typed JSON array.",
            object=[True, "false", None],
        )
    else:
        raise ValueError(split)
    return rows


if __name__ == "__main__":
    for split in ("pilot", "dev"):
        save(ROOT / (split + ".json"), panel(split))
