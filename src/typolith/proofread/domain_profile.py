"""Epoch-aware domain profiles, rare character palettes, historical search normalization, and linting."""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.proofread.clusters import _is_combining, _is_word_base, tokenize_words

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

_COMBINING_MARKS_RE = re.compile(r"[\u0300-\u036f\u0483-\u0489\u2de0-\u2dff\ua66f-\ua67d]+")

_SHARED_CYRILLIC_MAP: dict[str, str] = {
    "і": "и",
    "ї": "и",
    "ѵ": "и",
    "ѷ": "и",
    "ѣ": "е",
    "ѡ": "о",
    "ѿ": "от",
    "ꙍ": "о",
    "ѻ": "о",
    "ꙋ": "у",
    "ѹ": "у",
    "ѕ": "з",
    "ѧ": "я",
    "ѩ": "я",
    "ѫ": "у",
    "ѭ": "ю",
    "ѯ": "кс",
    "ѱ": "пс",
    "ѳ": "ф",
    "ё": "е",
    "ґ": "г",
    "є": "е",
    "ꙗ": "я",
    "ѥ": "е",
    "ꙁ": "з",
    "ꙃ": "з",
    "ꙅ": "з",
    "ᲂ": "о",
    "ꙑ": "ы",
    "ꙏ": "о",
    "ꙓ": "е",
    "ꙕ": "ю",
    "ꙙ": "я",
    "ꙛ": "ю",
    "ꙝ": "я",
    "ѽ": "о",
    "ꙉ": "д",
    "\ua67f": "",
}

_CU_ABBREVIATIONS: dict[str, str] = {
    "бг": "бог",
    "бга": "бога",
    "бгу": "богу",
    "бгом": "богом",
    "бже": "боже",
    "бжии": "божий",
    "бца": "богородица",
    "бцы": "богородицы",
    "бце": "богородице",
    "бцу": "богородицу",
    "гдь": "господь",
    "гда": "господа",
    "гду": "господу",
    "гди": "господи",
    "гдем": "господем",
    "црь": "царь",
    "цря": "царя",
    "црю": "царю",
    "црем": "царем",
    "стго": "святаго",
    "стыи": "святый",
    "стм": "святом",
    "стму": "святому",
    "сти": "святии",
    "иис": "иисус",
    "хс": "христос",
    "ха": "христа",
    "ху": "христу",
    "хм": "христом",
    "млсть": "милость",
    "млсти": "милости",
    "млтию": "милостию",
    "влдко": "владыко",
    "влдка": "владыка",
    "влдки": "владыки",
    "прпдбн": "преподобный",
    "прпдбна": "преподобна",
    "сн": "сын",
    "сна": "сына",
    "сну": "сыну",
    "дх": "дух",
    "дха": "духа",
    "дху": "духу",
    "дхом": "духом",
    "члвк": "человек",
    "члвка": "человека",
    "члвку": "человеку",
    "нбс": "небес",
    "нбси": "небеси",
    "нбсныи": "небесный",
    "апсл": "апостол",
    "евгл": "евангелие",
    "пррк": "пророк",
    "мчнк": "мученик",
    "свтль": "святитель",
}

_GREEK_MAP: dict[str, str] = {
    "ς": "σ",
    "ϝ": "σ",
    "ϛ": "στ",
}

BUILTIN_DOMAIN_PROFILES: dict[str, dict[str, Any]] = {
    "cu_synodal": {
        "id": "cu_synodal",
        "name": "Церковнославянская синодальная печать",
        "strip_final_hard_sign": True,
        "char_map": dict(_SHARED_CYRILLIC_MAP),
        "digraph_map": {"оу": "у"},
        "abbreviations": dict(_CU_ABBREVIATIONS),
        "palette": [
            {
                "group": "Исторические литеры",
                "chars": [
                    {"char": "ѣ", "label": "ѣ (ять)"},
                    {"char": "і", "label": "і (и десятиричное)"},
                    {"char": "ї", "label": "ї (ижеи)"},
                    {"char": "ѡ", "label": "ѡ (омега)"},
                    {"char": "ѿ", "label": "ѿ (от)"},
                    {"char": "ѻ", "label": "ѻ (он широкое)"},
                    {"char": "ꙋ", "label": "ꙋ (ук)"},
                    {"char": "ѧ", "label": "ѧ (юс малый)"},
                    {"char": "ѳ", "label": "ѳ (фита)"},
                    {"char": "ѵ", "label": "ѵ (ижица)"},
                    {"char": "ѕ", "label": "ѕ (зело)"},
                    {"char": "ѯ", "label": "ѯ (кси)"},
                    {"char": "ѱ", "label": "ѱ (пси)"},
                ],
            },
            {
                "group": "Диакритика и титла",
                "chars": [
                    {"char": "\u0483", "label": "◌҃ (титло)"},
                    {"char": "\u0301", "label": "◌́ (оксия)"},
                    {"char": "\u0300", "label": "◌̀ (вария)"},
                    {"char": "\u0311", "label": "◌̑ (камора)"},
                    {"char": "\u0486", "label": "◌҆ (звательцо)"},
                    {"char": "\u0484", "label": "◌҄ (палатализация)"},
                    {"char": "\u033e", "label": "◌̾ (ерок)"},
                ],
            },
        ],
        "custom_rules": [],
    },
    "cu_prenikon": {
        "id": "cu_prenikon",
        "name": "Старопечатная / дониконовская кириллица",
        "strip_final_hard_sign": True,
        "char_map": dict(_SHARED_CYRILLIC_MAP),
        "digraph_map": {"оу": "у"},
        "abbreviations": dict(_CU_ABBREVIATIONS),
        "palette": [
            {
                "group": "Старопечатные литеры и юсы",
                "chars": [
                    {"char": "ѣ", "label": "ѣ (ять)"},
                    {"char": "і", "label": "і"},
                    {"char": "ї", "label": "ї"},
                    {"char": "ѧ", "label": "ѧ (юс малый)"},
                    {"char": "ѫ", "label": "ѫ (юс большой)"},
                    {"char": "ѩ", "label": "ѩ (юс малый йотированный)"},
                    {"char": "ѭ", "label": "ѭ (юс большой йотированный)"},
                    {"char": "ꙗ", "label": "ꙗ (я йотированное)"},
                    {"char": "ѥ", "label": "ѥ (е йотированное)"},
                    {"char": "ꙁ", "label": "ꙁ (земля)"},
                    {"char": "ѡ", "label": "ѡ (омега)"},
                    {"char": "ѿ", "label": "ѿ (от)"},
                    {"char": "ꙋ", "label": "ꙋ (ук)"},
                    {"char": "ѹ", "label": "ѹ (диграф ук)"},
                    {"char": "ᲂу", "label": "ᲂу (ук составной)"},
                    {"char": "ѕ", "label": "ѕ (зело)"},
                    {"char": "ѯ", "label": "ѯ (кси)"},
                    {"char": "ѱ", "label": "ѱ (пси)"},
                    {"char": "ѳ", "label": "ѳ (фита)"},
                    {"char": "ѵ", "label": "ѵ (ижица)"},
                ],
            },
            {
                "group": "Надстрочные знаки",
                "chars": [
                    {"char": "\u0483", "label": "◌҃ (титло)"},
                    {"char": "\u0486", "label": "◌҆ (псили)"},
                    {"char": "\u0301", "label": "◌́ (оксия)"},
                    {"char": "\u0300", "label": "◌̀ (вария)"},
                    {"char": "\u0311", "label": "◌̑ (камора)"},
                    {"char": "\u0487", "label": "◌҇ (покрытие)"},
                    {"char": "\u033e", "label": "◌̾ (ерок)"},
                ],
            },
        ],
        "custom_rules": [],
    },
    "cu_early_print": {
        "id": "cu_early_print",
        "name": "Старопечатная кириллица XV–XIX вв.",
        "strip_final_hard_sign": True,
        "char_map": dict(_SHARED_CYRILLIC_MAP),
        "digraph_map": {"оу": "у"},
        "abbreviations": dict(_CU_ABBREVIATIONS),
        "palette": [
            {
                "group": "Старопечатные литеры XV–XIX вв.",
                "chars": [
                    {"char": "ѣ", "label": "ѣ (ять)"},
                    {"char": "і", "label": "і (и десятиричное)"},
                    {"char": "ї", "label": "ї (ижеи)"},
                    {"char": "ѡ", "label": "ѡ (омега)"},
                    {"char": "ѻ", "label": "ѻ (он широкое)"},
                    {"char": "ѽ", "label": "ѽ (отмега с титлом)"},
                    {"char": "ѿ", "label": "ѿ (от)"},
                    {"char": "ꙍ", "label": "ꙍ (омега широкая)"},
                    {"char": "ꙋ", "label": "ꙋ (монограф ук)"},
                    {"char": "ѹ", "label": "ѹ (диграф ук)"},
                    {"char": "ѧ", "label": "ѧ (юс малый)"},
                    {"char": "ѫ", "label": "ѫ (юс большой)"},
                    {"char": "ѩ", "label": "ѩ (юс малый йотированный)"},
                    {"char": "ѭ", "label": "ѭ (юс большой йотированный)"},
                    {"char": "ꙗ", "label": "ꙗ (а йотированное)"},
                    {"char": "ѥ", "label": "ѥ (е йотированное)"},
                    {"char": "ꙁ", "label": "ꙁ (земля)"},
                    {"char": "ѕ", "label": "ѕ (зело)"},
                    {"char": "ꙉ", "label": "ꙉ (джервь)"},
                    {"char": "ґ", "label": "ґ (гэ твёрдое)"},
                    {"char": "ѳ", "label": "ѳ (фита)"},
                    {"char": "ѵ", "label": "ѵ (ижица)"},
                    {"char": "ѯ", "label": "ѯ (кси)"},
                    {"char": "ѱ", "label": "ѱ (пси)"},
                    {"char": "ҁ", "label": "ҁ (коппа)"},
                ],
            },
            {
                "group": "Титла, диакритика и паерки",
                "chars": [
                    {"char": "\u0483", "label": "◌҃ (титло)"},
                    {"char": "\u0486", "label": "◌҆ (псили)"},
                    {"char": "\u0485", "label": "◌҅ (дасия)"},
                    {"char": "\u0301", "label": "◌́ (оксия)"},
                    {"char": "\u0300", "label": "◌̀ (вария)"},
                    {"char": "\u0311", "label": "◌̑ (камора)"},
                    {"char": "\u030f", "label": "◌̏ (кендема)"},
                    {"char": "\u0487", "label": "◌҇ (покрытие)"},
                    {"char": "\u033e", "label": "◌̾ (ерок)"},
                    {"char": "\ua66f", "label": "◌꙯ (взмет)"},
                    {"char": "\ua67c", "label": "◌꙼ (кавыка)"},
                    {"char": "\ua67d", "label": "◌꙽ (паерок комбинирующий)"},
                    {"char": "\ua67f", "label": "ꙿ (паерок выносной)"},
                ],
            },
            {
                "group": "Пунктуация и счёт",
                "chars": [
                    {"char": "\u00b7", "label": "· (средняя точка)"},
                    {"char": "\u0482", "label": "҂ (знак тысяч)"},
                    {"char": "\u2056", "label": "⁖ (троеточие)"},
                    {"char": "\u2058", "label": "⁘ (знак завершения статьи)"},
                    {"char": "\ua673", "label": "꙳ (звёздочка)"},
                ],
            },
        ],
        "custom_rules": [],
    },
    "ru_prereform": {
        "id": "ru_prereform",
        "name": "Дореформенная русская печать (до 1918 г.)",
        "strip_final_hard_sign": True,
        "char_map": {
            "ѣ": "е",
            "і": "и",
            "ї": "и",
            "ѳ": "ф",
            "ѵ": "и",
            "ё": "е",
        },
        "abbreviations": {
            "гг": "господа",
            "г": "год",
            "стр": "страница",
            "гл": "глава",
        },
        "palette": [
            {
                "group": "Дореформенные буквы",
                "chars": [
                    {"char": "ѣ", "label": "ѣ (ять строчная)"},
                    {"char": "Ѣ", "label": "Ѣ (Ять прописная)"},
                    {"char": "і", "label": "і (и десятиричное)"},
                    {"char": "І", "label": "І (И десятиричное)"},
                    {"char": "ѳ", "label": "ѳ (фита)"},
                    {"char": "Ѳ", "label": "Ѳ (Фита)"},
                    {"char": "ѵ", "label": "ѵ (ижица)"},
                    {"char": "Ѵ", "label": "Ѵ (Ижица)"},
                    {"char": "ъ", "label": "ъ (ер)"},
                ],
            }
        ],
        "custom_rules": [],
    },
    "hsbm_dict": {
        "id": "hsbm_dict",
        "name": "Исторические словари (ХСБМ)",
        "strip_final_hard_sign": True,
        "char_map": {
            **_SHARED_CYRILLIC_MAP,
            "ў": "у",
            "ł": "l",
            "ą": "a",
            "ę": "e",
            "ć": "c",
            "ń": "n",
            "ó": "o",
            "ś": "s",
            "ź": "z",
            "ż": "z",
        },
        "digraph_map": {"оу": "у"},
        "abbreviations": {
            **_CU_ABBREVIATIONS,
            "гсд": "господь",
            "гсда": "господа",
            "гсду": "господу",
            "кнз": "князь",
            "кнзя": "князя",
            "црквь": "церковь",
            "цркви": "церкви",
            "хрст": "христос",
            "хрста": "христа",
            "млстивыи": "милостивый",
        },
        "palette": [
            {
                "group": "Словарные и старобелорусские литеры",
                "chars": [
                    {"char": "і", "label": "і"},
                    {"char": "ў", "label": "ў (у неслоговое)"},
                    {"char": "ꙗ", "label": "ꙗ (я йотированное)"},
                    {"char": "ѧ", "label": "ѧ (юс малый)"},
                    {"char": "ꙋ", "label": "ꙋ (ук)"},
                    {"char": "ѣ", "label": "ѣ (ять)"},
                    {"char": "ѡ", "label": "ѡ (омега)"},
                    {"char": "ѿ", "label": "ѿ (от)"},
                    {"char": "ѳ", "label": "ѳ (фита)"},
                    {"char": "ѕ", "label": "ѕ (зело)"},
                    {"char": "ѯ", "label": "ѯ (кси)"},
                    {"char": "ґ", "label": "ґ"},
                    {"char": "є", "label": "є"},
                    {"char": "ѫ", "label": "ѫ (юс большой)"},
                    {"char": "\u0483", "label": "◌҃ (титло)"},
                    {"char": "\u0301", "label": "◌́ (ударение)"},
                ],
            },
            {
                "group": "Польские и редакционные знаки",
                "chars": [
                    {"char": "ł", "label": "ł"},
                    {"char": "Ł", "label": "Ł"},
                    {"char": "ą", "label": "ą"},
                    {"char": "ę", "label": "ę"},
                    {"char": "ó", "label": "ó"},
                    {"char": "ż", "label": "ż"},
                    {"char": "ś", "label": "ś"},
                    {"char": "ć", "label": "ć"},
                    {"char": "ń", "label": "ń"},
                    {"char": "ź", "label": "ź"},
                    {"char": "◊", "label": "◊ (словарный ромб)"},
                    {"char": "’", "label": "’ (апостроф)"},
                ],
            },
        ],
        "custom_rules": [],
    },
    "el_polytonic": {
        "id": "el_polytonic",
        "name": "Политонический древнегреческий",
        "strip_final_hard_sign": False,
        "char_map": dict(_GREEK_MAP),
        "abbreviations": {},
        "palette": [
            {
                "group": "Греческие знаки и придыхания",
                "chars": [
                    {"char": "\u0313", "label": "◌̓ (тонкое придыхание)"},
                    {"char": "\u0314", "label": "◌̔ (густое придыхание)"},
                    {"char": "\u0301", "label": "◌́ (оксия)"},
                    {"char": "\u0300", "label": "◌̀ (вария)"},
                    {"char": "\u0342", "label": "◌͂ (периспомена)"},
                    {"char": "\u0345", "label": "◌ͅ (подписная йота)"},
                    {"char": "ς", "label": "ς (конечная сигма)"},
                ],
            }
        ],
        "custom_rules": [],
    },
    "en_liturgical": {
        "id": "en_liturgical",
        "name": "Английская богослужебная печать (Пономарь / Типикон)",
        "strip_final_hard_sign": False,
        "char_map": {},
        "digraph_map": {},
        "abbreviations": {},
        "palette": [
            {
                "group": "Значки Типикона",
                "chars": [
                    {"char": "\U0001f540", "label": "🕀 (крест в круге)"},
                    {"char": "\U0001f541", "label": "🕁 (праздничный значок)"},
                    {"char": "\U0001f542", "label": "🕂 (полиелей / бдение)"},
                    {"char": "\U0001f543", "label": "🕃 (великое славословие)"},
                    {"char": "\U0001f544", "label": "🕄 (малый значок)"},
                    {"char": "\U0001f545", "label": "🕅 (маркова глава)"},
                ],
            },
            {
                "group": "Типографика и знаки",
                "chars": [
                    {"char": "—", "label": "— (длинное тире)"},
                    {"char": "–", "label": "– (среднее тире)"},
                    {"char": "’", "label": "’ (апостроф)"},
                    {"char": "“", "label": "“ (левая кавычка)"},
                    {"char": "”", "label": "” (правая кавычка)"},
                    {"char": "†", "label": "† (крестик)"},
                    {"char": "§", "label": "§ (параграф)"},
                ],
            },
        ],
        "custom_rules": [],
    },
    "acad_dict": {
        "id": "acad_dict",
        "name": "Академические словари XIX в. (ЦС / др.-рус. / греч. / лат.)",
        "strip_final_hard_sign": False,
        "char_map": {
            **_SHARED_CYRILLIC_MAP,
            **_GREEK_MAP,
        },
        "digraph_map": {"оу": "у"},
        "abbreviations": {
            "ср": "сравни",
            "см": "смотри",
            "лат": "латинский",
            "греч": "греческий",
            "церк": "церковный",
            "ст-сл": "старославянский",
            "мн": "множественное",
            "ед": "единственное",
            "род": "родительный",
            "дат": "дательный",
            "вин": "винительный",
            "твор": "творительный",
            "предл": "предложный",
            "г": "год",
            "л": "лист",
            "т": "том",
            "в": "век",
            "op": "opere",
            "cf": "confer",
            "cod": "codex",
        },
        "palette": [
            {
                "group": "Старославянские и церковнославянские литеры",
                "chars": [
                    {"char": "ѣ", "label": "ѣ (ять)"},
                    {"char": "і", "label": "і (и десятиричное)"},
                    {"char": "ѵ", "label": "ѵ (ижица)"},
                    {"char": "ѡ", "label": "ѡ (омега)"},
                    {"char": "ѿ", "label": "ѿ (от)"},
                    {"char": "ѧ", "label": "ѧ (юс малый)"},
                    {"char": "ѫ", "label": "ѫ (юс большой)"},
                    {"char": "ѯ", "label": "ѯ (кси)"},
                    {"char": "ѱ", "label": "ѱ (пси)"},
                    {"char": "ѳ", "label": "ѳ (фита)"},
                    {"char": "ꙗ", "label": "ꙗ (я йотированное)"},
                    {"char": "ꙋ", "label": "ꙋ (ук)"},
                    {"char": "ѥ", "label": "ѥ (е йотированное)"},
                    {"char": "\u0483", "label": "◌҃ (титло)"},
                ],
            },
            {
                "group": "Политоническая греческая диакритика",
                "chars": [
                    {"char": "\u0313", "label": "◌̓ (тонкое придыхание)"},
                    {"char": "\u0314", "label": "◌̔ (густое придыхание)"},
                    {"char": "\u0301", "label": "◌́ (оксия)"},
                    {"char": "\u0300", "label": "◌̀ (вария)"},
                    {"char": "\u0342", "label": "◌͂ (периспомена)"},
                    {"char": "\u0345", "label": "◌ͅ (подписная йота)"},
                    {"char": "ς", "label": "ς (конечная сигма)"},
                ],
            },
            {
                "group": "Словарные и латинские знаки",
                "chars": [
                    {"char": "—", "label": "— (длинное тире)"},
                    {"char": "–", "label": "– (среднее тире)"},
                    {"char": "◊", "label": "◊ (словарный ромб)"},
                    {"char": "ʹ", "label": "ʹ (мягкий знак-штрих)"},
                    {"char": "͵", "label": "͵ (числовой знак тысяч)"},
                ],
            },
        ],
        "custom_rules": [],
    },
}

_PROFILE_ALIASES: dict[str, str] = {
    "cu": "cu_synodal",
    "cs": "cu_synodal",
    "cu_synodal": "cu_synodal",
    "cu-synodal": "cu_synodal",
    "cu_prenikon": "cu_prenikon",
    "cu-prenikon": "cu_prenikon",
    "prenikon": "cu_prenikon",
    "early-cyrillic": "cu_early_print",
    "early_cyrillic": "cu_early_print",
    "early_cyrillic_v1": "cu_early_print",
    "cu-early-print": "cu_early_print",
    "cu_early_print": "cu_early_print",
    "church_slavonic_early": "cu_early_print",
    "ru_prereform": "ru_prereform",
    "ru-prereform": "ru_prereform",
    "prereform": "ru_prereform",
    "ru-old": "ru_prereform",
    "pre-1918": "ru_prereform",
    "pre_1918": "ru_prereform",
    "hsbm": "hsbm_dict",
    "hsbm_dict": "hsbm_dict",
    "hsbm-dict": "hsbm_dict",
    "belarusian-hist": "hsbm_dict",
    "belarusian_hist": "hsbm_dict",
    "be-old": "hsbm_dict",
    "el": "el_polytonic",
    "grc": "el_polytonic",
    "el_polytonic": "el_polytonic",
    "el-polytonic": "el_polytonic",
    "polytonic": "el_polytonic",
    "en": "en_liturgical",
    "en-liturgical": "en_liturgical",
    "en_liturgical": "en_liturgical",
    "english-liturgical": "en_liturgical",
    "acad_dict": "acad_dict",
    "acad-dict": "acad_dict",
    "academic_dict": "acad_dict",
    "academic-dict": "acad_dict",
    "acad_dict_v1": "acad_dict",
}

_PREREFORM_I_EXCEPTIONS_RE = re.compile(
    r"^(миро|мирск|сине|наи|переи|прии|прио|приу|полуи|воин|триипостас"
    r"|пяти[аеоуяю]|шести[аеоуяю]|семи[аеоуяю]|восьми[аеоуяю]|девяти[аеоуяю]|десяти[аеоуяю])",
    re.IGNORECASE,
)
_PREREFORM_HARD_CONSONANTS = set("бвгдзклмнпрстфхц")
_PREREFORM_FINAL_ALLOWED_BARE = {
    "без", "в", "во", "до", "за", "из", "к", "ко", "над", "об", "от", "по",
    "под", "пред", "при", "про", "с", "со", "у", "чрез", "или", "но", "да",
    "а", "и", "о", "же", "ли", "бы", "не", "ни", "он", "онъ", "мы", "вы",
    "ты", "год", "г", "стр", "гл", "ст", "т", "св", "им", "см",
}
_LATIN_LOOKALIKE_RE = re.compile(r"[aeopcxiyAEOPCXMTHBK]")
_ROMAN_NUMERAL_RE = re.compile(r"^[IVXLCDM]+$")


def _has_invalid_double_titlo(tok: str) -> bool:
    """Return True when multiple titlos in a token stack, lead, or sit on adjacent base letters."""
    titlo_positions: list[int] = []
    base_idx = -1
    for ch in tok:
        if _is_word_base(ch):
            base_idx += 1
        elif ch == "\u0483":
            titlo_positions.append(base_idx)
    if len(titlo_positions) < 2:
        return False
    if len(titlo_positions) >= 3 or any(b < 0 for b in titlo_positions):
        return True
    return (titlo_positions[1] - titlo_positions[0]) <= 1


def _is_roman_numeral_inflection(tok: str) -> bool:
    """Return True for valid Roman numerals with Cyrillic inflection suffix like `XVII-мъ` or `XIX-го`."""
    if "-" not in tok:
        return False
    parts = [p for p in tok.split("-") if p]
    if len(parts) < 2 or not _ROMAN_NUMERAL_RE.match(parts[0]):
        return False
    for tail in parts[1:]:
        tail_has_lat = any("LATIN" in unicodedata.name(c, "") for c in tail if c.isalpha())
        if tail_has_lat:
            return False
    return True


def resolve_domain_profile_key(script_profile: str | None) -> str:
    """Resolve user/project script_profile string to a built-in domain profile key."""
    raw = (script_profile or "").strip().lower()
    if raw in _PROFILE_ALIASES:
        return _PROFILE_ALIASES[raw]
    if any(tok in raw for tok in ("early_cyrillic", "early-cyrillic", "early_print", "early-print", "slavonic_early")):
        return "cu_early_print"
    if "prenikon" in raw or "donikon" in raw:
        return "cu_prenikon"
    if "prereform" in raw or "1918" in raw:
        return "ru_prereform"
    if "hsbm" in raw or "belarus" in raw:
        return "hsbm_dict"
    if "greek" in raw or "polytonic" in raw or raw.startswith("el"):
        return "el_polytonic"
    if "english" in raw or "liturgical" in raw or raw.startswith("en-") or raw.startswith("en_"):
        return "en_liturgical"
    if any(tok in raw for tok in ("acad_dict", "acad-dict", "academic_dict", "academic-dict")):
        return "acad_dict"
    return "cu_synodal"


def load_domain_profile(
    script_profile: str | None = None,
    pack_dir: Path | None = None,
) -> dict[str, Any]:
    """Load built-in domain profile optionally overlaid with pack `domain_profile.json` and `palette.json`."""
    key = resolve_domain_profile_key(script_profile)
    profile = copy.deepcopy(BUILTIN_DOMAIN_PROFILES[key])
    if pack_dir is None:
        return profile

    p_dir = Path(pack_dir)
    if p_dir.is_file():
        p_dir = p_dir.parent

    dp_file = p_dir / "domain_profile.json"
    if dp_file.is_file():
        try:
            overlay = json.loads(dp_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            overlay = {}
        if isinstance(overlay, dict):
            if isinstance(overlay.get("id"), str) and overlay["id"].strip():
                profile["id"] = overlay["id"].strip()
            if isinstance(overlay.get("name"), str) and overlay["name"].strip():
                profile["name"] = overlay["name"].strip()
            if "strip_final_hard_sign" in overlay:
                profile["strip_final_hard_sign"] = bool(overlay["strip_final_hard_sign"])
            if isinstance(overlay.get("char_map"), dict):
                profile["char_map"].update(
                    {str(k): str(v) for k, v in overlay["char_map"].items() if k}
                )
            if isinstance(overlay.get("digraph_map"), dict):
                profile.setdefault("digraph_map", {}).update(
                    {str(k).lower(): str(v).lower() for k, v in overlay["digraph_map"].items() if k and v}
                )
            if isinstance(overlay.get("abbreviations"), dict):
                profile["abbreviations"].update(
                    {str(k).lower(): str(v).lower() for k, v in overlay["abbreviations"].items() if k and v}
                )
            if isinstance(overlay.get("palette"), list) and overlay["palette"]:
                profile["palette"] = overlay["palette"]
            if isinstance(overlay.get("custom_rules"), list):
                profile["custom_rules"] = overlay["custom_rules"]

    pal_file = p_dir / "palette.json"
    if pal_file.is_file():
        try:
            pal_obj = json.loads(pal_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pal_obj = None
        if isinstance(pal_obj, dict) and isinstance(pal_obj.get("groups"), list):
            profile["palette"] = pal_obj["groups"]
        elif isinstance(pal_obj, list):
            profile["palette"] = pal_obj

    return profile


def _as_profile_dict(profile: dict[str, Any] | str | None) -> dict[str, Any]:
    if isinstance(profile, dict):
        return profile
    return load_domain_profile(profile)


def normalize_token_for_search(token: str, profile: dict[str, Any] | str | None) -> list[str]:
    """Normalize a single diplomatic token into searchable modern form(s)."""
    prof = _as_profile_dict(profile)
    char_map: dict[str, str] = prof.get("char_map") or {}
    digraph_map: dict[str, str] = prof.get("digraph_map") or {}
    abbr_map: dict[str, str] = prof.get("abbreviations") or {}
    strip_hard = bool(prof.get("strip_final_hard_sign", False))

    nfkd = unicodedata.normalize("NFKD", (token or "").lower())
    mapped: list[str] = []
    for ch in nfkd:
        if unicodedata.category(ch) == "Mn":
            continue
        if _is_word_base(ch):
            mapped.append(char_map.get(ch, ch))
    base = "".join(mapped)
    if not base:
        return []

    variants: list[str] = []
    stripped = base[:-1] if (strip_hard and len(base) >= 2 and base.endswith("ъ")) else base
    if stripped:
        variants.append(stripped)
    if base != stripped:
        variants.append(base)

    base_probes = [p for p in (stripped, base) if p]
    if digraph_map:
        for probe in list(base_probes):
            folded = probe
            for src, dst in digraph_map.items():
                if src and src in folded:
                    folded = folded.replace(src, dst)
            if folded and folded != probe:
                if folded not in variants:
                    variants.append(folded)
                if folded not in base_probes:
                    base_probes.append(folded)

    for probe in base_probes:
        expanded = abbr_map.get(probe)
        if expanded and expanded not in variants:
            variants.append(expanded)
    return variants


def normalize_for_search(text: str, profile: dict[str, Any] | str | None = None) -> str:
    """Build normalized searchable text layer from a historical diplomatic string."""
    prof = _as_profile_dict(profile)
    out_tokens: list[str] = []
    for tok, _s, _e in tokenize_words(text or ""):
        out_tokens.extend(normalize_token_for_search(tok, prof))
    return " ".join(out_tokens)


def find_matched_diplomatic_spans(
    text: str,
    query: str,
    profile: dict[str, Any] | str | None = None,
) -> list[dict[str, Any]]:
    """Locate exact character spans in raw diplomatic `text` matching modern `query` tokens."""
    prof = _as_profile_dict(profile)
    q_norms = [
        norm
        for q_tok, _s, _e in tokenize_words(query or "")
        for norm in normalize_token_for_search(q_tok, prof)
    ]
    if not q_norms:
        return []
    q_set = set(q_norms)

    spans: list[dict[str, Any]] = []
    for tok, start, end in tokenize_words(text or ""):
        tok_norms = normalize_token_for_search(tok, prof)
        matched = [n for n in tok_norms if n in q_set]
        if matched:
            spans.append(
                {
                    "start": start,
                    "end": end,
                    "word": tok,
                    "matched_as": matched[0],
                }
            )
    return spans


def lint_text_for_profile(
    text: str,
    profile: dict[str, Any] | str | None = None,
) -> list[dict[str, Any]]:
    """Run epoch-aware orthographic and encoding checks on a single line of text."""
    prof = _as_profile_dict(profile)
    pid = str(prof.get("id") or "cu_synodal")
    issues: list[dict[str, Any]] = []
    if not text:
        return issues

    n = len(text)
    for tok, start, end in tokenize_words(text):
        has_cyr = any("CYRILLIC" in unicodedata.name(c, "") for c in tok if c.isalpha())
        has_lat = any("LATIN" in unicodedata.name(c, "") for c in tok if c.isalpha())
        has_grc = any("GREEK" in unicodedata.name(c, "") for c in tok if c.isalpha())

        if pid == "acad_dict":
            mixed = (
                (int(has_cyr) + int(has_lat) + int(has_grc)) >= 2
                and not _is_roman_numeral_inflection(tok)
            )
            mixed_msg = "Смешаны буквы разных алфавитов в одном слове"
        else:
            mixed = (
                has_cyr
                and has_lat
                and _LATIN_LOOKALIKE_RE.search(tok) is not None
                and not _is_roman_numeral_inflection(tok)
            )
            mixed_msg = "Смешаны латинские и кириллические буквы в одном слове"

        if mixed:
            issues.append(
                {
                    "offset": start,
                    "length": end - start,
                    "word": tok,
                    "rule": "mixed_script_lookalike",
                    "severity": "error",
                    "message": mixed_msg,
                    "suggestion": None,
                }
            )
            continue

        # Diacritic sanity check
        comb_run = 0
        seen_base = False
        broken_dia = False
        for ch in tok:
            if _is_combining(ch):
                if not seen_base:
                    broken_dia = True
                    break
                comb_run += 1
                if comb_run >= (4 if pid == "acad_dict" else 3):
                    broken_dia = True
                    break
            elif _is_word_base(ch):
                seen_base = True
                comb_run = 0
        if broken_dia:
            issues.append(
                {
                    "offset": start,
                    "length": end - start,
                    "word": tok,
                    "rule": "broken_diacritic",
                    "severity": "warning",
                    "message": "Повреждённая или избыточная диакритика",
                    "suggestion": None,
                }
            )

        tok_low = unicodedata.normalize("NFC", tok.lower())
        tok_plain = _COMBINING_MARKS_RE.sub("", tok_low)
        trailing_break = end < n and text[end] in (".", "-", "\u2010", "\u2011", "\u00ac")

        if pid == "ru_prereform" and has_cyr and not has_lat:
            m_iv = re.search(r"и([аеёиоуыэюяѣй])", tok_plain)
            if m_iv and not _PREREFORM_I_EXCEPTIONS_RE.match(tok_plain):
                idx_i = m_iv.start()
                cand_word = tok[:idx_i] + ("І" if tok[idx_i].isupper() else "і") + tok[idx_i + 1 :]
                issues.append(
                    {
                        "offset": start,
                        "length": end - start,
                        "word": tok,
                        "rule": "prereform_i_before_vowel",
                        "severity": "warning",
                        "message": "В дореформенной орфографии перед гласной ожидается і десятеричное",
                        "suggestion": cand_word,
                    }
                )

            if (
                not trailing_break
                and len(tok_plain) >= 3
                and tok_plain[-1] in _PREREFORM_HARD_CONSONANTS
                and tok_plain not in _PREREFORM_FINAL_ALLOWED_BARE
            ):
                issues.append(
                    {
                        "offset": start,
                        "length": end - start,
                        "word": tok,
                        "rule": "prereform_missing_hard_sign",
                        "severity": "warning",
                        "message": "Слово оканчивается на твёрдую согласную без ъ на конце",
                        "suggestion": tok + "ъ",
                    }
                )

        if pid in ("cu_synodal", "cu_prenikon", "cu_early_print") and has_cyr and not has_lat:
            if any(ch in tok_plain for ch in ("ё", "э")):
                issues.append(
                    {
                        "offset": start,
                        "length": end - start,
                        "word": tok,
                        "rule": "cu_modern_letter_leak",
                        "severity": "warning",
                        "message": "Обнаружена буква современного русского алфавита (ё/э) в церковнославянском тексте",
                        "suggestion": None,
                    }
                )
            if _has_invalid_double_titlo(tok):
                issues.append(
                    {
                        "offset": start,
                        "length": end - start,
                        "word": tok,
                        "rule": "cu_double_titlo",
                        "severity": "warning",
                        "message": "Два титла в пределах одного слова",
                        "suggestion": None,
                    }
                )

    for rule in prof.get("custom_rules") or []:
        if not isinstance(rule, dict):
            continue
        pat = rule.get("pattern")
        if not isinstance(pat, str) or not pat:
            continue
        try:
            rx = re.compile(pat)
        except re.error:
            continue
        for m in rx.finditer(text):
            issues.append(
                {
                    "offset": m.start(),
                    "length": max(1, m.end() - m.start()),
                    "word": m.group(0),
                    "rule": str(rule.get("rule") or "pack_custom_rule"),
                    "severity": str(rule.get("severity") or "warning"),
                    "message": str(rule.get("message") or "Нарушение правила профиля пака"),
                    "suggestion": rule.get("suggestion"),
                }
            )

    return issues


def lint_project_orthography(
    project: TypolithProject,
    *,
    pack_dir: Path | None = None,
    max_issues: int = 500,
) -> dict[str, Any]:
    """Run epoch-aware orthographic linting across all pages in `project`."""
    prof = load_domain_profile(project.manifest.script_profile, pack_dir=pack_dir)
    all_issues: list[dict[str, Any]] = []
    by_rule: dict[str, int] = {}

    for pid in project.manifest.pages:
        page = project.get_page(pid)
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not ln.text:
                    continue
                for iss in lint_text_for_profile(ln.text, prof):
                    by_rule[iss["rule"]] = by_rule.get(iss["rule"], 0) + 1
                    all_issues.append(
                        {
                            "page_id": page.id,
                            "page_index": page.index,
                            "line_id": ln.id,
                            "line_status": ln.status,
                            "line_text": ln.text,
                            **iss,
                        }
                    )

    cap = max(1, int(max_issues))
    shown = all_issues[:cap]
    return {
        "profile_id": prof["id"],
        "profile_name": prof["name"],
        "total_issues": len(all_issues),
        "shown_issues": len(shown),
        "omitted_issues": max(0, len(all_issues) - len(shown)),
        "by_rule": by_rule,
        "issues": shown,
    }
