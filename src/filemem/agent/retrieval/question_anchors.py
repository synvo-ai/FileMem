"""Names and literals in the question that a search must not lose."""

import re

from filemem.agent.service import RunService


class QuestionAnchors(RunService):
    """Names and literals in the question that a search must not lose."""

    def profile_queries(self, query):
        """Return explicit named anchors omitted by a model-written profile query.

        A profile search can drift to a nearby person or workflow when the
        model paraphrases away a named subject from the user's question. Keep
        these extra lexical probes question-derived and bounded; they are
        discovery signals, not evidence or a replacement for reading.
        """
        if not self.run.profile.is_required():
            return []
        query_terms = {
            token.casefold()
            for token in re.findall(r"[\w-]+", str(query or ""), re.UNICODE)
        }
        question_tokens = re.findall(r"[\w-]+", self.run.question, re.UNICODE)
        if not question_tokens:
            return []
        sentence_openers = {
            "a", "an", "can", "do", "does", "how", "i", "my", "the",
            "what", "when", "where", "which", "who", "why",
            "january", "february", "march", "april", "may", "june", "july",
            "august", "september", "october", "november", "december",
            "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        }
        anchors = []
        for index, token in enumerate(question_tokens):
            if index == 0 or token.casefold() in sentence_openers:
                continue
            if not re.fullmatch(r"[A-Z][a-z]{2,}(?:['’][A-Z]?[a-z]+)?", token):
                continue
            normalized = token.casefold()
            normalized = normalized.removesuffix("'s").removesuffix("’s")
            if len(normalized) < 4 or normalized in query_terms:
                continue
            if normalized not in anchors:
                anchors.append(normalized)
            if len(anchors) == 2:
                break
        return anchors

    def literal_queries(self, query):
        """Probe distinctive question literals omitted by a model-written query.

        These bounded lexical probes preserve user-supplied identifiers when a
        model paraphrase drops or mistypes them. They discover candidates only;
        selected evidence and every observed candidate still pass the ordinary
        scope, lineage and live-validation paths.
        """
        query_text = str(query or "").casefold()
        candidates = []
        patterns = (
            r'[`\"]([^`\"\n]{2,80})[`\"]',
            r"(?<!\w)[A-Z][A-Z0-9]{2,}(?!\w)",
            r"(?<!\w)(?=[A-Za-z0-9-]{4,}(?!\w))(?=[A-Za-z0-9-]*[A-Za-z])"
            r"(?=[A-Za-z0-9-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?(?!\w)",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, self.run.question):
                value = match.group(1) if match.lastindex else match.group(0)
                value = " ".join(value.split()).strip()
                normalized = value.casefold()
                if (not value or re.fullmatch(r"[a-f0-9]{32}", normalized)
                        or normalized in query_text
                        or any(normalized == prior.casefold() for prior in candidates)):
                    continue
                candidates.append(value)
                if len(candidates) >= 2:
                    return candidates
        return candidates

    def lexical_query(self, query):
        """Keep a compact probe of informative user wording dropped by rewriting."""
        original = re.sub(
            r"\A\s*Use only FileMem source_id [a-f0-9]{32}; do not inspect any other source\.\s*",
            "", self.run.question, flags=re.IGNORECASE,
        ).strip()
        if not original or len(original) > 4000:
            return None
        common = {
            "a", "an", "and", "are", "as", "at", "be", "can", "do", "does",
            "could", "for", "from", "has", "have", "how", "i", "in", "is", "it", "me",
            "my", "of", "on", "or", "please", "the", "their", "them", "there",
            "these", "this", "to", "was", "we", "what", "when", "where", "which",
            "will", "would", "should", "shall", "might", "must", "with", "you", "your",
        }
        month_date = re.compile(
            r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
            r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
            r"dec(?:ember)?)\.?\s+\d{1,2}(?:\s*[-–—/]\s*\d{1,2})?"
            r"(?:,?\s+\d{4})?\b",
            re.IGNORECASE,
        )
        weekday_date = re.compile(
            r"\b(?:mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|"
            r"fri(?:day)?|sat(?:urday)?|sun(?:day)?)\.?[,]?\s+\d{1,2}"
            r"(?:\s*[-–—/]\s*\d{1,2})?(?:,?\s+\d{4})?\b",
            re.IGNORECASE,
        )
        date_numbers = set()
        for date_match in (*month_date.finditer(original), *weekday_date.finditer(original)):
            # Keep the second day of a range such as "March 3–4, 2021"
            # even when the model query kept only the first day. These are
            # search anchors, not date parsing.
            date_numbers.update(re.findall(r"\d{1,4}", date_match.group()))
        date_numbers.update(re.findall(r"(?<!\w)\d{4}[-/]\d{1,2}[-/]\d{1,2}(?!\w)", original))
        original_tokens = [
            token.casefold() for token in re.findall(r"[\w-]+", original, re.UNICODE)
            if ((len(token) >= 5 and token.casefold() not in common)
                or token in date_numbers)
        ]
        query_terms = {
            token.casefold() for token in re.findall(r"[\w-]+", str(query or ""), re.UNICODE)
        }
        omitted = list(dict.fromkeys(token for token in original_tokens if token not in query_terms))
        if not omitted:
            return None
        # Catalog probes have a 200-character contract. Keep several omitted
        # terms in question order so the probe retains context such as a
        # marked/highlighted cue without resending the full question.
        return " ".join(omitted[:8])[:180]

    def mandatory_name_phrases(self):
        """Contextual location mentions navigate; they do not name a required file.

        This is a narrow lexical distinction, not entity recognition. Keep such
        phrases in discovery, but do not force an unrelated path open just
        because it shares a place/setting mentioned in the request.
        """
        required = []
        for phrase in self.name_phrases(self.run.question):
            mentions = list(re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", self.run.question))
            contextual = all(re.search(
                r"\b(?:in|at|near|around|within|across|outside|inside|throughout|visiting)\s+"
                r"(?:the\s+)?(?:(?:city|country|region|state)\s+of\s+)?$",
                self.run.question[:match.start()], re.IGNORECASE,
            ) for match in mentions)
            if not contextual:
                required.append(phrase)
        return required

    @staticmethod
    def name_phrases(question):
        """Extract proper-name phrases, splitting `_` and `-` at match time."""
        ignored = {
            "based", "between", "what", "which", "who", "when", "where", "why", "how",
            "the", "this", "that", "my", "your", "please", "can", "do",
            "did", "does", "is", "are", "was", "were", "ms", "mr", "mrs",
            "dr", "prof", "january", "february", "march", "april", "may",
            "june", "july", "august", "september", "october", "november",
            "december", "monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday",
        }
        question = str(question or "")
        matches = list(re.finditer(
            r"(?<!\w)[A-Z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*(?!\w)", question,
        ))
        groups, current, prior_end = [], [], None
        for match in matches:
            value = match.group(0)
            if value.casefold() in ignored or (len(value) < 3 and not current and not value.isupper()):
                if current:
                    groups.append(" ".join(current))
                    current = []
                prior_end = None
                continue
            if current and prior_end is not None and question[prior_end:match.start()].isspace():
                current.append(value)
            else:
                if current:
                    groups.append(" ".join(current))
                current = [value]
            prior_end = match.end()
        if current:
            groups.append(" ".join(current))
        # Short tokens stay inside a name ("PC Financial", "Part A"): dropping
        # them leaves a generic word that matches unrelated files ("Part A" would
        # anchor a Part B file). A name needs one token of 3+.
        groups = [group for group in groups if any(len(token) >= 3 for token in group.split())]
        return list(dict.fromkeys(groups))[:3]
