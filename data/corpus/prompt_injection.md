# Prompt injection and defenses

Prompt injection happens when text controlled by an attacker changes what an LLM application does. In direct prompt injection the attacker types the instructions. In indirect prompt injection, described by Greshake et al. (2023) in "Not what you've signed up for", the instructions hide inside content the application retrieves, such as web pages, emails or documents. Agents with tools are at higher risk, because injected instructions can trigger actions such as sending email or fetching URLs that leak data.

The OWASP Top 10 for LLM Applications lists prompt injection as LLM01, its top risk.

## Defenses

No single defense is complete, so defenses are layered. Spotlighting (Hines et al., Microsoft, 2024) marks untrusted text so the model can tell it apart from instructions, using delimiting, datamarking (interleaving a special character such as ^ between words) or encoding such as base64. The authors report that spotlighting reduced attack success rates from over 50% to under 2% in their experiments.

Input and output classifiers flag likely injections. Least privilege limits what a successful injection can do: tool allowlists, egress restrictions and human confirmation for risky actions. Automated red-teaming measures the attack success rate before and after each defense.
