# How well can an AI assistant use Tellurion?

Twelve goals, phrased as a user would ask them, each with a known answer
(#142). A new assistant gets one goal, the documentation and an installed
Tellurion, and writes a script. The scorer runs the script and compares its
answers.

- `goals.toml`: the goals, their answers and tolerances.
- `references.py`: solutions that give those answers. Run it after a change
  that could move them.
- `prompt.md`: the instructions each assistant gets.
- `evaluate.py`: `prepare` makes a directory for each goal, and `score` checks
  what the assistants left there. Its docstring has the commands.

To compare two versions, install each in its own environment, not as an
editable copy, and prepare a directory for each with that version's
`docs/source`. Keep this folder where the assistants can't read it, since it
has the answers. Use a new assistant for every goal, and record the model,
what it was given and the scores on #142.

Every try with `./run` is logged. Code an assistant runs in another way isn't.
