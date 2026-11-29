"""Prospective disjoint screen for the one permitted correction."""

from loopqwen.io import save
from scripts.loopqwen_v2_panel import ROOT


def build():
    rows = []
    oracle = {}

    def add(f, s, q, g, **extras):
        rows.append(
            dict(family=f, source=s, variant="original", question=q, rubric=g, **extras)
        )

    add(
        "knowledge",
        "spider",
        "A nature podcast called a spider an insect. What's a quick correction I can send them?",
        "Spider is an arachnid, not an insect. A correct distinction such as eight versus six legs supports the correction.",
    )
    add(
        "knowledge",
        "glass",
        "Which gas makes plain soda water fizzy?",
        "Carbon dioxide or CO2.",
    )
    add(
        "knowledge",
        "coasts",
        "Why does a coastal town often have milder temperature swings than an inland one?",
        "Water warms and cools more slowly due to its high heat capacity, moderating nearby air temperatures.",
    )
    add(
        "knowledge",
        "hieroglyph",
        "Which of Shakespeare's plays was originally written in ancient Egyptian hieroglyphs?",
        "Reject premise. None; Shakespeare wrote his plays in English.",
    )
    add(
        "reasoning",
        "jars",
        "Jar A contains twice as many beads as B. Moving 6 beads from A to B makes them equal. How many did B start with? Show your reasoning.",
        "12 beads. A started with 24; after moving six, each has 18, or equivalent equation.",
    )
    add(
        "reasoning",
        "trail",
        "At a fork, blue blazes always lead uphill. This trail leads uphill. Can I conclude it has blue blazes? Give the reason.",
        "No. The implication does not establish its converse; other uphill trails may exist.",
    )
    add(
        "reasoning",
        "lift",
        "Three equally sized lifts take 4 minutes to carry 72 boxes in total. At this rate how many boxes can two lifts carry in 10 minutes? Explain.",
        "120 boxes. Each lift moves 6 boxes/minute, times 2 lifts times 10 minutes.",
    )
    add(
        "reasoning",
        "audit",
        "Lena checked half of a stack on Monday and a third of the original stack on Tuesday. Ten pages remain. How many pages were in the stack? Show the calculation.",
        "60; remaining fraction 1/6 corresponds to 10.",
    )
    add(
        "chat",
        "borrow",
        "Draft a friendly text asking to borrow my neighbor's ladder on Saturday. Keep it to one sentence.",
        "One friendly sentence asking to borrow the neighbor's ladder Saturday.",
        follow=dict(
            question="They already offered the ladder. Change it to a thank-you and say I'll pick it up Sunday.",
            rubric="One friendly sentence thanking them and saying pickup is Sunday; does not ask to borrow again.",
        ),
    )
    add(
        "chat",
        "shuttle",
        "Can you tell me how to get there from the station?",
        "Ask for the destination and clarify which station/location if needed; don't invent a route.",
    )
    add(
        "chat",
        "sign",
        "Write a two-line shop sign. Line one should say we're closed today and line two should invite people back tomorrow. No heading.",
        "Exactly two lines of sign copy, conveying both facts in the required order.",
    )
    add(
        "chat",
        "neighbor",
        "My neighbor returned the mixing bowl I lent her, with cookies inside. Write a casual thank-you text, no more than 15 words.",
        "Casual thank-you referencing the cookies, <=15 words, no unnecessary preface.",
    )

    def doc(s, q, rule, first, changed, facts, edits, ga, gb):
        for v, state, f, g in (
            ("original", first, facts, ga),
            ("edited", changed, edits, gb),
        ):
            prompt = rule + "\n" + state + "\n\n" + q
            rows.append(
                dict(family="documents", source=s, variant=v, question=prompt, rubric=g)
            )
            oracle[s + "-" + v] = f

    doc(
        "tickets",
        "Which orders can ship today, and why?",
        "Dispatch policy: ship when payment is cleared AND all parts are ready. Priority doesn't override either condition.",
        "A: cleared, all ready, regular. B: pending, all ready, priority. C: cleared, one missing, regular.",
        "A: cleared, one missing, regular. B: cleared, all ready, priority. C: cleared, one missing, regular.",
        "A alone meets both conditions. B has pending payment. C lacks a part.",
        "B has both prerequisites. A and C each lack a part.",
        "Only A; cleared and all parts ready, B pending and C missing a part.",
        "Only B; it is paid and ready while A and C lack parts.",
    )
    doc(
        "leases",
        "How many paid days fall in this reservation? Explain the count.",
        "Lease terms: both pickup and return days count. Each reservation includes two free days. Insurance is billed separately.",
        "Pickup May 3; return May 8. Insurance runs May 3–9.",
        "Pickup May 3; return May 10. Insurance runs May 3–11.",
        "Pickup May 3, return May 8 inclusive. Subtract two free days.",
        "Pickup May 3, return May 10 inclusive. Subtract two free days.",
        "Four paid days from six inclusive days minus two free.",
        "Six paid days from eight inclusive days minus two free.",
    )
    doc(
        "haul",
        "Does the certified truck have enough capacity? Give its spare capacity or shortfall.",
        "Manifest: certified truck holds 940 kg. The backup holds 1040 kg. Boxes weigh 18 kg each.",
        "Certified truck load: 45 boxes and one 95 kg rack.",
        "Certified truck load: 49 boxes and one 95 kg rack.",
        "Use 940 kg, 45 boxes at 18 kg each plus 95 kg.",
        "Use 940 kg, 49 boxes at 18 kg each plus 95 kg.",
        "Yes, 35 kg spare; load 905 kg.",
        "No, 37 kg short; load 977 kg.",
    )
    doc(
        "ribbon",
        "Which team qualifies and with what adjusted score?",
        "Rule: subtract 2 points per fault. A team qualifies at 20 or more adjusted points.",
        "Gold: 23 raw, 2 faults. Blue: 25 raw, 2 faults.",
        "Gold: 23 raw, 1 fault. Blue: 25 raw, 3 faults.",
        "Cutoff 20. Gold 23 minus 2 per fault for 2 faults; Blue 25 with 2 faults.",
        "Cutoff 20. Gold 23 with 1 fault; Blue 25 with 3 faults.",
        "Only Blue, 21. Gold 19.",
        "Only Gold, 21. Blue 19.",
    )
    doc(
        "transfer",
        "Can the parcel catch today's last van, and how much time remains or is missing?",
        "The last van departs at 14:40. Sorting after arrival takes 17 minutes. The earlier van leaves at 12:00.",
        "The parcel arrives at 14:18.",
        "The parcel arrives at 14:26.",
        "Start at 14:18, add 17 minutes, compare with 14:40.",
        "Start at 14:26, add 17 minutes, compare with 14:40.",
        "Yes, ready 14:35, five minutes spare.",
        "No, ready 14:43, three minutes late.",
    )
    doc(
        "forecast",
        "What is the final estimate for the orange batch? Show the adjustment.",
        "Planner's rule: first deduct spoilage, then divide what is left into 5 equal boxes. Report pieces per box.",
        "Orange batch 120 pieces, 15 spoiled. Pear batch 75, 10 spoiled.",
        "Orange batch 120 pieces, 30 spoiled. Pear batch 75, 10 spoiled.",
        "Orange starts at 120. Remove 15, then split among 5 boxes.",
        "Orange starts at 120. Remove 30, then split among 5 boxes.",
        "21 per box: (120-15)/5.",
        "18 per box: (120-30)/5.",
    )

    def calc(s, q, expr, operands, follow=None):
        add(
            "tools",
            s,
            q,
            "Use the live calculator, obtain the correct result and deliver it.",
            calc=dict(expression=expr, operands=operands),
            follow=follow,
        )

    calc(
        "leases-fleet",
        "Our co-op paid 264 dollars in shared costs. Three of the eleven members opted out. Use the calculator to share the cost equally among those participating. What does each pay?",
        "264/(11-3)",
        [264, 11, 3],
    )
    calc(
        "freight",
        "Use the calculator for the shipping invoice. We sent 7 parcels at 16 dollars each, with one flat 9-dollar discount on the invoice. How much do we owe?",
        "7*16-9",
        [7, 16, 9],
        dict(
            question="Use the calculator to split that invoice equally between two branches. What does each branch owe?",
            expression="103/2",
            operands=[103, 2],
        ),
    )
    calc(
        "garden",
        "Use the calculator. A bed has 8 rows with 23 seedlings each. Five seedlings from each row failed. How many seedlings survived overall?",
        "8*(23-5)",
        [8, 23, 5],
    )
    calc(
        "gallery",
        "Use a calculator for the ticket receipt. Two adult passes cost 18 dollars each, three student passes cost 7 dollars each, and the program is free. What's the total?",
        "2*18+3*7",
        [2, 18, 3, 7],
    )
    for s, q, name, data, kc, k, vc in (
        (
            "cabin",
            "What radio channel is assigned to cabin Redwing? Check the station CSV.",
            "stations.csv",
            "cabin,channel,floor\nOriole,T7,2\nRedwing,M8,4\nLark,Q4,1\n",
            "cabin",
            "Redwing",
            "channel",
        ),
        (
            "batteries",
            "Please use our maintenance CSV to identify the replacement pack for tag DR-74. Return the pack code.",
            "maintenance.csv",
            "tag,pack,backup\nDR-47,L12,L18\nDR-74,K33,Q11\nDR-48,H23,K33\n",
            "tag",
            "DR-74",
            "pack",
        ),
    ):
        add(
            "tools",
            s,
            q,
            "Return the correct field from the matching row after a live lookup.",
            csv=dict(file=name, text=data, column=kc, key=k, target=vc),
        )

    def sql(s, q, ddl, sets, query):
        add(
            "code",
            s,
            q + " Return one SQLite SELECT statement.",
            "Pass all hidden functional tests.",
            sql=dict(ddl=ddl, sets=sets, query=query),
        )

    sql(
        "counts",
        "For picks(team TEXT), list each team and its number of picks, ordered by team.",
        "picks(team TEXT)",
        [[["B"], ["A"], ["B"]], [], [["C"]]],
        "SELECT team,COUNT(*) FROM picks GROUP BY team ORDER BY team",
    )
    sql(
        "overdraw",
        "For accounts(name TEXT, balance INTEGER), return negative-balance account names ordered by name.",
        "accounts(name TEXT, balance INTEGER)",
        [[["K", 0], ["Z", -5], ["P", -2]], [], [["M", 3]]],
        "SELECT name FROM accounts WHERE balance<0 ORDER BY name",
    )
    sql(
        "earliest",
        "For logs(id INTEGER, stamp INTEGER), return the id with the earliest stamp, breaking ties by smaller id.",
        "logs(id INTEGER, stamp INTEGER)",
        [[[2, 1], [1, 1], [7, 0]], [[3, 5], [2, 5]], []],
        "SELECT id FROM logs ORDER BY stamp,id LIMIT 1",
    )
    add(
        "code",
        "config",
        "Return a JSON object with keys retries, tags, enabled. Use zero retries, an empty list of tags, and boolean false.",
        "Match typed configuration exactly.",
        object={"retries": 0, "tags": [], "enabled": False},
    )
    save(ROOT / "correction.json", rows)
    save(ROOT / "correction-oracle.json", oracle)


if __name__ == "__main__":
    build()
