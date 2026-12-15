# RefBot

RefBot answers questions about the IFAB Laws of the Game using evidence from a selected edition.

## Language

**Live evaluation**

A benchmark of how RefBot handles a question from the initial edition check through the final ruling or refusal. It distinguishes refusals made during the edition check from refusals made by the model.

**Retrieval-only evaluation**

A benchmark of which rulebook passages a search finds and how much expected evidence remains in the selected context.

**Follow-up question**

A question that can refer to earlier questions in the same conversation. Earlier questions clarify meaning, and a fresh search of the selected edition supplies the evidence.

**Question answering**

The process of deciding whether a question belongs to the selected edition, finding relevant passages and checking each claim against its cited quotations before releasing a ruling.

**Selected context**

The rulebook passages retained as evidence for a question after applying passage and length limits. A passage can rank highly in search and still be absent from the selected context.
