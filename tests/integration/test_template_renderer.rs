//! Chat templates rendered in the program's own child (`inference::chat_template::apart`), through
//! the real binary: the same prompts as rendered here, and a template that ends its child costs the
//! node a failed render.

use std::time::{Duration, Instant};

use swarmllm::inference::chat_template::{apart, apply_chat_template};
use swarmllm::types::{ChatMessage, Role, ToolTurn};

fn turn(role: Role, content: &str) -> ChatMessage {
    ChatMessage {
        role,
        content: content.into(),
        images: Vec::new(),
        tool: ToolTurn::default(),
    }
}

fn rendered(template: &str, tools: Option<&[serde_json::Value]>) -> Option<String> {
    let messages = [
        turn(
            Role::System,
            "Answer briefly. \"Quotes\", \\ and ünïcode 🐝.",
        ),
        turn(Role::User, "What is the weather?\nIn Paris."),
        turn(Role::Assistant, "Sunny."),
        turn(Role::User, "And tomorrow?"),
    ];
    apply_chat_template(template, &messages, "<s>", "</s>", true, tools, None)
}

#[test]
fn a_template_is_rendered_apart_as_it_is_here_and_ends_only_its_child() {
    let fixtures = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/inference/chat_template/fixtures"
    );
    let files = std::fs::read_dir(fixtures).expect("the fixtures");
    let mut templates: Vec<(String, String)> = files
        .filter_map(|file| {
            let path = file.ok()?.path();
            let text = std::fs::read_to_string(&path).ok()?;
            (path.extension()? == "jinja").then(|| (path.display().to_string(), text))
        })
        .collect();
    templates.sort();
    assert!(templates.len() > 5, "{}", templates.len());
    let tools = [serde_json::json!({"type": "function", "function": {
        "name": "get_weather", "description": "The weather", "parameters": {
            "type": "object", "required": ["zone", "city"], "properties": {
                "zone": {"type": "string"}, "city": {"type": "string"},
                "days": {"type": "number", "default": 1.0}}}}})];
    let all = || -> Vec<Option<String>> {
        let both = templates
            .iter()
            .flat_map(|(_, text)| [rendered(text, None), rendered(text, Some(&tools))]);
        both.collect()
    };
    let here = all();
    assert!(here.iter().flatten().count() > templates.len());
    apart::render_apart_in(env!("CARGO_BIN_EXE_swarmllm").into());
    let began = Instant::now();
    let there = all();
    println!("{} renders apart: {:?}", there.len(), began.elapsed());
    for (at, (here, there)) in here.iter().zip(&there).enumerate() {
        assert_eq!(here, there, "{}", templates[at / 2].0);
    }

    // Values and sources nested without end, and a text that fills the memory. Each ends a child, or
    // is read by its larger stack where this thread's would have run out; the node goes on, and a
    // template that ended two children is not tried a third time.
    let ordinary = "{% for m in messages %}{{ m.content }}{% endfor %}";
    for hostile in [
        "{%set n=namespace()%}{%set n.a=n%}{{n}}".to_string(),
        "{%set n=namespace()%}{%set n.a=n%}{{n|tojson}}".to_string(),
        "{%set n=namespace()%}{%for i in range(99999)%}{%set n.a=[n.a]%}{%endfor%}x".to_string(),
        // Two gigabytes of text, by twenty-seven doublings.
        "{%set n=namespace(a='sixteen letters.')%}{%for i in range(27)%}{%set n.a=n.a+n.a%}{%endfor%}x"
            .to_string(),
        format!("{{{{ {}1 }}}}", "-".repeat(100_000)),
        format!("{{{{ 1{} }}}}", "+1".repeat(60_000)),
        format!("{{% for {}", "(".repeat(150_000)),
    ] {
        let began = Instant::now();
        for _ in 0..3 {
            let prompt = rendered(&hostile, None);
            let read = prompt.as_deref() == Some("x") && hostile.contains("range(99999)");
            assert!(prompt.is_none() || read, "{}: {prompt:?}", &hostile[..30]);
            let next = rendered(ordinary, None);
            assert!(next.is_some_and(|p| p.contains("And tomorrow?")));
        }
        let took = began.elapsed();
        println!("{took:?}: {}", &hostile[..30]);
        assert!(
            took < Duration::from_secs(15),
            "{took:?}: {}",
            &hostile[..30]
        );
    }
}
