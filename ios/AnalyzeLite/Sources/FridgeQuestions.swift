// The fridge clips' objects and question wordings (fridge/, fridge2/), for the Ask tab. Each template
// produces exactly the wording make_questions.py writes into the evaluation sets, so a question asked on the
// phone is one the method was tested on. Where the sets have several wordings, the one the app's default
// setting answered best on both fridge sets: order questions as lettered options (75% right) rather than
// "the X or the Y" (50%). Count questions are left out (25%).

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
                Template(label: "Which came out first?", question: "Which object did I pick up first? A) \(a) B) \(b). Answer with the letter."),
                Template(label: "Which went in first?", question: "What did I put in the fridge first? A) \(a) B) \(b). Answer with the letter."),
            ]
        }
        t += [
            Template(label: "\(a) on the shelf at the start?", question: "\(there(a)) on the shelf at the start of the video? Answer yes or no."),
            Template(label: "\(a) on the shelf at the end?", question: "\(there(a)) on the shelf at the end of the video? Answer yes or no."),
        ]
        if a == "yogurt" || a == "pickles" {
            let thing = a == "pickles" ? "pickle jar" : a
            t += [
                Template(label: "What happens to the \(thing)?", question: "What happens to the \(thing)? It goes from A) open to closed B) closed to open. Answer with the letter."),
                Template(label: "\(thing) open at the start?", question: "Is the \(thing) open at the start of the video? Answer yes or no."),
                Template(label: "\(thing) open at the end?", question: "Is the \(thing) open at the end of the video? Answer yes or no."),
            ]
        }
        if a == "eggs" {
            t += [Template(label: "More or fewer eggs?", question: "Does the number of eggs on the shelf go up or down? Answer up or down.")]
        }
        return t
    }
}
