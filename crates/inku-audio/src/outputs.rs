//! The audio outputs there are to choose from, as PipeWire lists them.

use std::process::{Command, Stdio};

/// An audio output (speakers, a headset, a virtual one).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    /// PipeWire's name for it: stays the same from one day to the next.
    pub name: String,
    /// What the desktop calls it.
    pub label: String,
}

/// The outputs there are now. Asks PipeWire's `pw-cli` (some ms: not for the UI thread); an
/// error when it is missing or PipeWire does not run.
pub fn outputs() -> std::io::Result<Vec<Output>> {
    let out = Command::new("pw-cli").args(["ls", "Node"]).stdin(Stdio::null()).stderr(Stdio::null()).output()?;
    if !out.status.success() {
        return Err(std::io::Error::other("PipeWire does not answer"));
    }
    Ok(parse(&String::from_utf8_lossy(&out.stdout)))
}

/// `pw-cli ls Node`: a line `id N, type ...` per node, then its properties as `key = "value"`.
fn parse(list: &str) -> Vec<Output> {
    let mut found = Vec::new();
    let (mut name, mut label, mut plays) = (None::<String>, None::<String>, false);
    for line in list.lines().map(str::trim).chain(["id end"]) {
        if line.starts_with("id ") {
            if let (Some(name), true) = (name.take(), plays) {
                found.push(Output { label: label.take().unwrap_or_else(|| name.clone()), name });
            }
            (name, label, plays) = (None, None, false);
        } else if let Some((key, value)) = line.split_once(" = ") {
            let value = value.trim_matches('"').to_string();
            match key.trim_start_matches(['*', ' ', '\t']) {
                "node.name" => name = Some(value),
                "node.description" => label = Some(value),
                "media.class" => plays = matches!(value.as_str(), "Audio/Sink" | "Audio/Duplex"),
                _ => {}
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_outputs_and_no_microphones() {
        let list = "\tid 61, type PipeWire:Interface:Node/3\n \t\tnode.description = \"Mic\"\n \t\tnode.name = \"alsa_input.usb\"\n \t\tmedia.class = \"Audio/Source\"\n\
            \tid 62, type PipeWire:Interface:Node/3\n \t\tnode.description = \"Built-in Audio\"\n \t\tnode.name = \"alsa_output.pci\"\n \t\tmedia.class = \"Audio/Sink\"\n\
            \tid 70, type PipeWire:Interface:Node/3\n \t\tnode.name = \"bare\"\n \t\tmedia.class = \"Audio/Sink\"\n";
        let output = |name: &str, label: &str| Output { name: name.into(), label: label.into() };
        assert_eq!(parse(list), [output("alsa_output.pci", "Built-in Audio"), output("bare", "bare")]);
    }
}
