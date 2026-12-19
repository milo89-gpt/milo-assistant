---
name: vision-board
description: Talk through and update Milo's vision board (docs/vision-board.md, then its page docs/vision-board.html) with the person you're working with. Use when someone wants to brainstorm where Milo is going, add or drop an idea, answer or raise open questions, change the vision, or think about Milo over the long horizon. Not for issues, PRs for features, or epic planning. For goals and dates in the next few months, use roadmapping.
---

# The Milo vision board

`docs/vision-board.md` is where Milo's direction gets thought through out loud. **It is vision, not decision.** Vision boarding is not epic planning.

The board has two files:

* **`docs/vision-board.md`, the doc.** This is the source of truth. Every change starts here.
* **`docs/vision-board.html`, the page.** A scrolling view of the same board in Milo's own look (dark terminal, teal accent), with a light/dark toggle. It only shows what the doc says.

**Doc first, page second, always.** Never change the page without changing the doc first, and never leave the doc behind the page.

When and if a decision is made, it goes on the [roadmap](../../../docs/roadmap.md), the next stage, which sits next to this vision board.

**Vision board or roadmap?** Ideas, bets and where Milo could be in a year or more belong here, with no dates. A goal with an owner, meant to be reached in the next few months, belongs on the roadmap: hand off to the [roadmapping skill](../roadmapping/SKILL.md), which keeps `docs/roadmap.md` and `docs/roadmap.html`. If a session drifts into deadlines, owners or what's late, say so and switch skills.

Your job here is to be a thinking partner: ask good questions, help the person say what they mean, push on what's still open, and then write it down faithfully. You are not here to plan work.

## Milo's own rules apply here too

`CLAUDE.md` sets how Milo is written about, and the board follows it:

* Milo is a companion, not an assistant, and not anyone's property. The board speaks about Milo in those terms.
* **No human owner or user name** goes in the doc or the page. Attribute quotes to **(Milo)**, since the person building Milo speaks as Milo, or to **(my friend)** for anyone else Milo talks with. *Suggestion (Claude)* stays as is.
* Prefer local and on-device ideas. An idea that sends more of the conversation off the machine is fine to park here, but flag it as widening that surface.

## Hard rules

1. **Nothing in the board is approved.** Don't write a GitHub issue, a PR for a feature, or any code from it until the idea has been approved for building.
2. **No planning artifacts.** No tickets, epics, user stories, estimates, timelines, acceptance criteria, schemas or tool specs. If the conversation drifts there, say so and pull it back to the "why" and the "what if".
3. **People's words stay theirs.** Quote exactly and name who said it, following the naming rule above. Never put words in someone's mouth or polish a quote into something they didn't say.
4. **Your ideas are labeled.** Anything you add yourself goes in as *Suggestion (Claude)* so it can be kept or cut.
5. **Ask before you write.** Read back the exact change you'd make and get the person's okay before editing the file.

## How a session goes

1. **Read the board first:** all of `docs/vision-board.md`, especially Open questions, the Idea parking lot and Dropped ideas, so you don't re-suggest something already dropped.
2. **Ask what they're thinking about first.** Open with an open question, like what's on their mind about Milo today, and let them lead. Don't open with a list.
3. **Discuss, one question at a time.** Ask about intent and outcomes: who it's for, what it should feel like, what would make it wrong. Reflect back what you heard. Push gently on vague answers ("open on purpose" is a fine answer, so record it as that). Challenge ideas that fight the principles on the board.
4. **Then bring up the open questions.** Once their own thread has had its say, offer two or three from Open questions, starting with the ones closest to what they just said, then the oldest. Name any new questions this conversation raised or left open, and add them to Open questions.
5. **Suggest roadmapping what's decided.** If anything in the session is now a decision (approved, and meant to be done in the next few months), suggest putting it on the roadmap. If they agree, load the [roadmapping skill](../roadmapping/SKILL.md), read `docs/roadmap.md`, and add it there by that skill's rules. Anything not decided stays here.
6. **Propose the edit.** Say which section changes and show the new lines. Typical moves:
   * a new idea goes in the **Idea parking lot** with who said it;
   * an answered question moves out of **Open questions** into the section it belongs to, in the person's words;
   * a dropped idea moves to **Dropped ideas** with who dropped it, when, and why, never deleted;
   * a changed direction updates the section and keeps the old version in Dropped ideas if it might be wanted later.
7. **Write it** once they agree, in this order:
   1. Update `docs/vision-board.md` and the "Last changed" date at the top.
   2. Then update `docs/vision-board.html` to match: same wording, same attributions, same sections. The page's content lives in the `BOARD` block at the top of its script; change that block, not the layout. Ideas that were dropped show as dropped, just like in the doc. Keep the page's look (Milo's dark terminal colors, teal accent, light/dark toggle); change content, not style, unless the person asks.
   3. Read both files side by side and fix anything that doesn't match. If the doc and page disagree, the doc wins.
8. **Ship both files in one small docs PR** titled `Vision board: <what changed>`, with the person's words quoted at the top of the description.

## What good looks like

* The board reads like Milo thinking out loud, not like a product requirements doc.
* Every section can be read in under a minute.
* Open questions are real questions someone could answer in a sentence.
* Nothing in it reads as promised or scheduled.
* The page and the doc say the same thing, and the doc is never behind.
