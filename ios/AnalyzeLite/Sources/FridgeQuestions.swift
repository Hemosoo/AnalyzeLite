// The fridge clips' objects and question wordings (fridge/, fridge2/), for the Ask tab. Each template
// produces exactly the wording make_questions.py writes into the evaluation sets, so a question asked on the
// phone is one the method was tested on.

enum FridgeQuestions {
    /// Every object in the two fridge sets, as the questions name them.
    static let objects = ["yogurt", "pickles", "mustard", "ketchup", "lemon", "banana", "orange", "pear", "lime", "eggs"]

    struct Template {
        let label: String
        let question: String
    }

    private static func plural(_ o: String) -> Bool { o.hasSuffix("s") && !o.hasSuffix("ss") }
    private static func article(_ o: String) -> String { "aeiou".contains(o.first ?? "x") ? "an" : "a" }
    private static func there(_ o: String) -> String { plural(o) ? "Are there \(o)" : "Is there \(article(o)) \(o)" }

    static func templates(_ a: String, _ b: String) -> [Template] {
        var t = [
            Template(label: "\(a) in the video?", question: "\(there(a)) in the video? Answer yes or no."),
            Template(label: "\(a) taken out?", question: "Did I pick up the \(a)? Answer yes or no."),
            Template(label: "\(a) put in?", question: "Did I put the \(a) in the fridge? Answer yes or no."),
        ]
        if a != b {
            t += [
                Template(label: "Which came out first?", question: "Which object did I pick up first, the \(a) or the \(b)?"),
                Template(label: "Which went in first?", question: "What did I put in the fridge first, the \(a) or the \(b)?"),
            ]
        }
        t += [
            Template(label: "\(a) on the shelf at the start?", question: "\(there(a)) on the shelf at the start of the video? Answer yes or no."),
            Template(label: "\(a) on the shelf at the end?", question: "\(there(a)) on the shelf at the end of the video? Answer yes or no."),
        ]
        if a == "yogurt" || a == "pickles" {
            let thing = a == "pickles" ? "pickle jar" : a
            t += [
                Template(label: "\(thing) open at the start?", question: "Is the \(thing) open at the start of the video? Answer yes or no."),
                Template(label: "\(thing) open at the end?", question: "Is the \(thing) open at the end of the video? Answer yes or no."),
            ]
        }
        t += [
            Template(label: "How many taken out?", question: "How many objects did I pick up? Answer with a number."),
            Template(label: "How many put in?", question: "How many things did I put in the fridge? Answer with a number."),
        ]
        if plural(a) {
            t += [
                Template(label: "How many \(a) at the end?", question: "How many \(a) are on the shelf at the end of the video? Answer with a number."),
                Template(label: "\(a): more or fewer?", question: "Does the number of \(a) on the shelf go up or down? Answer up or down."),
            ]
        }
        return t
    }
}
