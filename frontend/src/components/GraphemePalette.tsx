import { useEffect, useMemo, useState } from "react";
import { getMessages } from "../i18n";
import { apiUrl } from "../platform";
import type { DomainProfileResponse, LangCode } from "../types";

type GlyphIconKind =
  | "titlo"
  | "pokrytie"
  | "psili_cu"
  | "pokrytie_psili"
  | "acute"
  | "grave"
  | "kamora"
  | "kendema"
  | "erok"
  | "thousands"
  | "asterisk_cu"
  | "dasia_gr"
  | "psili_gr"
  | "perispomeni_gr"
  | "iota_sub_gr";

interface GraphemeItem {
  label?: string;
  icon?: GlyphIconKind;
  isSuperscript?: boolean;
  insert: string;
  title: string;
  titleEn: string;
}

function GlyphMarkSvg({ kind }: { kind: GlyphIconKind }) {
  switch (kind) {
    case "titlo":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M5 17 L5 13 L23 13 L23 9" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "pokrytie":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M5 18 C8 10, 20 10, 23 18" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "psili_cu":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <circle cx="12.5" cy="9.5" r="2.2" fill="currentColor" />
          <path d="M12 8 C17 8, 19 13, 15 18 C13 20, 11 21, 9 20.5" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "pokrytie_psili":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M5 14 C8 7, 20 7, 23 14" stroke="currentColor" strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="13" cy="16" r="1.5" fill="currentColor" />
          <path d="M13 15 C16.5 15, 17.5 18.5, 14.5 21.5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "acute":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M11 21 L18 7" stroke="currentColor" strokeWidth="2.8" strokeLinecap="round" />
        </svg>
      );
    case "grave":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M10 7 L17 21" stroke="currentColor" strokeWidth="2.8" strokeLinecap="round" />
        </svg>
      );
    case "kamora":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M6 18 C9 9, 19 9, 22 18" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "kendema":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M8 8 L13 20 M16 8 L21 20" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
        </svg>
      );
    case "erok":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M16 6 C11 8, 11 13, 15 15 C19 17, 17 21, 12 22" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "thousands":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M19 6 L9 22 M10 11.5 L16.5 13.5 M12 16 L18.5 18" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "asterisk_cu":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path
            d="M14 6 L14 22 M7.07 10 L20.93 18 M20.93 10 L7.07 18"
            stroke="currentColor"
            strokeWidth="2.1"
            strokeLinecap="round"
          />
        </svg>
      );
    case "dasia_gr":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <circle cx="16" cy="9" r="2.2" fill="currentColor" />
          <path d="M16 7.5 C10.5 8.5, 9.5 14.5, 13 18.5 C15 20.5, 17.5 21, 19 20" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "psili_gr":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <circle cx="12" cy="9" r="2.2" fill="currentColor" />
          <path d="M12 7.5 C17.5 8.5, 18.5 14.5, 15 18.5 C13 20.5, 10.5 21, 9 20" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "perispomeni_gr":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M5 16.5 C8 10, 12 10, 14 14 C16 18, 20 18, 23 11.5" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "iota_sub_gr":
      return (
        <svg viewBox="0 0 28 28" width="22" height="22" className="glyph-svg" aria-hidden="true" fill="none">
          <path d="M14.5 6.5 L14.5 19 C14.5 21, 12.8 22, 11 21.5" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
  }
}

const PALETTE_GROUPS: Record<string, GraphemeItem[]> = {
  "ЦС / СК": [
    { label: "ѣ", insert: "ѣ", title: "Ять строчная (U+0463)", titleEn: "Yat small (U+0463)" },
    { label: "Ѣ", insert: "Ѣ", title: "Ять заглавная (U+0462)", titleEn: "Yat capital (U+0462)" },
    { label: "ѿ", insert: "ѿ", title: "От малая (U+047F)", titleEn: "Ot small (U+047F)" },
    { label: "Ѿ", insert: "Ѿ", title: "От заглавная (U+047E)", titleEn: "Ot capital (U+047E)" },
    { label: "ꙋ", insert: "ꙋ", title: "Ук малый (U+A64B)", titleEn: "Uk small (U+A64B)" },
    { label: "Ꙋ", insert: "Ꙋ", title: "Ук заглавный (U+A64A)", titleEn: "Uk capital (U+A64A)" },
    { label: "ѡ", insert: "ѡ", title: "Омега малая (U+0461)", titleEn: "Omega small (U+0461)" },
    { label: "Ѡ", insert: "Ѡ", title: "Омега заглавная (U+0460)", titleEn: "Omega capital (U+0460)" },
    { label: "ѻ", insert: "ѻ", title: "О широкое малая (U+047B)", titleEn: "Broad O small (U+047B)" },
    { label: "Ѻ", insert: "Ѻ", title: "О широкое заглавная (U+047A)", titleEn: "Broad O capital (U+047A)" },
    { label: "є", insert: "є", title: "Е широкое малая (U+0454)", titleEn: "Wide E small (U+0454)" },
    { label: "Є", insert: "Є", title: "Е широкое заглавная (U+0404)", titleEn: "Wide E capital (U+0404)" },
    { label: "і", insert: "і", title: "И десятеричное малая (U+0456)", titleEn: "Dotted I small (U+0456)" },
    { label: "І", insert: "І", title: "И десятеричное заглавная (U+0406)", titleEn: "Dotted I capital (U+0406)" },
    { label: "ї", insert: "ї", title: "Ижеи с точками (U+0457)", titleEn: "Yi small (U+0457)" },
    { label: "ѧ", insert: "ѧ", title: "Юс малый малая (U+0467)", titleEn: "Little Yus small (U+0467)" },
    { label: "Ѧ", insert: "Ѧ", title: "Юс малый заглавная (U+0466)", titleEn: "Little Yus capital (U+0466)" },
    { label: "ѫ", insert: "ѫ", title: "Юс большой (U+046B)", titleEn: "Big Yus small (U+046B)" },
    { label: "ѯ", insert: "ѯ", title: "Кси малая (U+046F)", titleEn: "Ksi small (U+046F)" },
    { label: "ѱ", insert: "ѱ", title: "Пси малая (U+0471)", titleEn: "Psi small (U+0471)" },
    { label: "ѳ", insert: "ѳ", title: "Фита малая (U+0473)", titleEn: "Fita small (U+0473)" },
    { label: "Ѳ", insert: "Ѳ", title: "Фита заглавная (U+0472)", titleEn: "Fita capital (U+0472)" },
    { label: "ѵ", insert: "ѵ", title: "Ижица малая (U+0475)", titleEn: "Izhitsa small (U+0475)" },
    { label: "Ѵ", insert: "Ѵ", title: "Ижица заглавная (U+0474)", titleEn: "Izhitsa capital (U+0474)" },
    { label: "ѷ", insert: "ѷ", title: "Ижица с кендемой (U+0477)", titleEn: "Izhitsa with kendema (U+0477)" },
    { label: "ѕ", insert: "ѕ", title: "Зело малая (U+0455)", titleEn: "Dze / Zelo small (U+0455)" },
    { label: "ꙁ", insert: "ꙁ", title: "Земля (U+A641)", titleEn: "Zemlya small (U+A641)" },
    { label: "ꙗ", insert: "ꙗ", title: "Аз йотированный (U+A657)", titleEn: "Iotified A (U+A657)" },
    { label: "ѥ", insert: "ѥ", title: "Е йотированное (U+0465)", titleEn: "Iotified E (U+0465)" },
    { label: "ѽ", insert: "ѽ", title: "Омега с великим апострофом (U+047D)", titleEn: "Omega with titlo (U+047D)" },
    { label: "ꙍ", insert: "ꙍ", title: "Омега широкая (U+A64D)", titleEn: "Broad Omega (U+A64D)" },
  ],
  "Титла и знаки": [
    { icon: "titlo", insert: "\u0483", title: "Титло (U+0483)", titleEn: "Titlo (U+0483)" },
    { icon: "pokrytie", insert: "\u0484", title: "Покрытие / мягкость (U+0484)", titleEn: "Palatalization / Pokrytie (U+0484)" },
    { icon: "psili_cu", insert: "\u0486", title: "Псилия / звательце (U+0486)", titleEn: "Psili / Zvatel'tse (U+0486)" },
    { icon: "pokrytie_psili", insert: "\u0487", title: "Покрытие с придыханием (U+0487)", titleEn: "Pokrytie + Psili (U+0487)" },
    { icon: "acute", insert: "\u0301", title: "Оксия / острое ударение (U+0301)", titleEn: "Acute accent / Oksiya (U+0301)" },
    { icon: "grave", insert: "\u0300", title: "Вария / тяжкое ударение (U+0300)", titleEn: "Grave accent / Variya (U+0300)" },
    { icon: "kamora", insert: "\u0311", title: "Камора / облечённое (U+0311)", titleEn: "Kamora / Inverted breve (U+0311)" },
    { icon: "kendema", insert: "\u030f", title: "Кендема / двойной гравис (U+030F)", titleEn: "Double grave / Kendema (U+030F)" },
    { icon: "erok", insert: "\u033e", title: "Ерок / паерок (U+033E)", titleEn: "Erok / Paerok (U+033E)" },
    { icon: "thousands", insert: "\u0482", title: "Знак тысячи (U+0482)", titleEn: "Cyrillic thousands sign (U+0482)" },
    { icon: "asterisk_cu", insert: "\ua673", title: "Звёздочка славянская (U+A673)", titleEn: "Slavonic asterisk (U+A673)" },
  ],
  "Выносные": [
    { label: "в", isSuperscript: true, insert: "\u2de1", title: "Выносная В (U+2DE1)", titleEn: "Superscript V (U+2DE1)" },
    { label: "г", isSuperscript: true, insert: "\u2de2", title: "Выносная Г (U+2DE2)", titleEn: "Superscript G (U+2DE2)" },
    { label: "д", isSuperscript: true, insert: "\u2de3", title: "Выносная Д / Добро-титло (U+2DE3)", titleEn: "Superscript D / Dobro-titlo (U+2DE3)" },
    { label: "ж", isSuperscript: true, insert: "\u2de4", title: "Выносная Ж (U+2DE4)", titleEn: "Superscript Zh (U+2DE4)" },
    { label: "з", isSuperscript: true, insert: "\u2de5", title: "Выносная З (U+2DE5)", titleEn: "Superscript Z (U+2DE5)" },
    { label: "л", isSuperscript: true, insert: "\u2de7", title: "Выносная Л (U+2DE7)", titleEn: "Superscript L (U+2DE7)" },
    { label: "м", isSuperscript: true, insert: "\u2de8", title: "Выносная М (U+2DE8)", titleEn: "Superscript M (U+2DE8)" },
    { label: "н", isSuperscript: true, insert: "\u2de9", title: "Выносная Н (U+2DE9)", titleEn: "Superscript N (U+2DE9)" },
    { label: "о", isSuperscript: true, insert: "\u2dea", title: "Выносная О / Он-титло (U+2DEA)", titleEn: "Superscript O / On-titlo (U+2DEA)" },
    { label: "р", isSuperscript: true, insert: "\u2dec", title: "Выносная Р / Рцы-титло (U+2DEC)", titleEn: "Superscript R / Rtsy-titlo (U+2DEC)" },
    { label: "с", isSuperscript: true, insert: "\u2ded", title: "Выносная С / Слово-титло (U+2DED)", titleEn: "Superscript S / Slovo-titlo (U+2DED)" },
    { label: "т", isSuperscript: true, insert: "\u2dee", title: "Выносная Т (U+2DEE)", titleEn: "Superscript T (U+2DEE)" },
    { label: "х", isSuperscript: true, insert: "\u2def", title: "Выносная Х (U+2DEF)", titleEn: "Superscript Kh (U+2DEF)" },
    { label: "ч", isSuperscript: true, insert: "\u2df1", title: "Выносная Ч (U+2DF1)", titleEn: "Superscript Ch (U+2DF1)" },
  ],
  "Дорев.": [
    { label: "ѣ", insert: "ѣ", title: "Ять строчная (U+0463)", titleEn: "Yat small (U+0463)" },
    { label: "Ѣ", insert: "Ѣ", title: "Ять заглавная (U+0462)", titleEn: "Yat capital (U+0462)" },
    { label: "і", insert: "і", title: "И десятеричное строчное (U+0456)", titleEn: "Dotted I small (U+0456)" },
    { label: "І", insert: "І", title: "И десятеричное заглавное (U+0406)", titleEn: "Dotted I capital (U+0406)" },
    { label: "ї", insert: "ї", title: "Ижеи с точками (U+0457)", titleEn: "Yi small (U+0457)" },
    { label: "ѳ", insert: "ѳ", title: "Фита строчная (U+0473)", titleEn: "Fita small (U+0473)" },
    { label: "Ѳ", insert: "Ѳ", title: "Фита заглавная (U+0472)", titleEn: "Fita capital (U+0472)" },
    { label: "ѵ", insert: "ѵ", title: "Ижица строчная (U+0475)", titleEn: "Izhitsa small (U+0475)" },
    { label: "Ѵ", insert: "Ѵ", title: "Ижица заглавная (U+0474)", titleEn: "Izhitsa capital (U+0474)" },
    { label: "ѷ", insert: "ѷ", title: "Ижица с кендемой (U+0477)", titleEn: "Izhitsa with double grave (U+0477)" },
    { label: "ъ", insert: "ъ", title: "Ер твёрдый (U+044A)", titleEn: "Hard sign / Yer (U+044A)" },
  ],
  "Бел./Ист.": [
    { label: "ў", insert: "ў", title: "У нескладовае строчное (U+045E)", titleEn: "Short U small (U+045E)" },
    { label: "Ў", insert: "Ў", title: "У нескладовае заглавное (U+040E)", titleEn: "Short U capital (U+040E)" },
    { label: "ґ", insert: "ґ", title: "Г взрывное строчное (U+0491)", titleEn: "Ghe with upturn small (U+0491)" },
    { label: "Ґ", insert: "Ґ", title: "Г взрывное заглавное (U+0490)", titleEn: "Ghe with upturn capital (U+0490)" },
    { label: "і", insert: "і", title: "И десятеричное (U+0456)", titleEn: "Dotted I small (U+0456)" },
    { label: "І", insert: "І", title: "И десятеричное заглавное (U+0406)", titleEn: "Dotted I capital (U+0406)" },
    { label: "ї", insert: "ї", title: "Ї (U+0457)", titleEn: "Yi small (U+0457)" },
    { label: "є", insert: "є", title: "Є (U+0454)", titleEn: "Ye small (U+0454)" },
    { label: "ѣ", insert: "ѣ", title: "Ять строчная (U+0463)", titleEn: "Yat small (U+0463)" },
    { label: "Ѣ", insert: "Ѣ", title: "Ять заглавная (U+0462)", titleEn: "Yat capital (U+0462)" },
    { label: "ꙋ", insert: "ꙋ", title: "Ук (U+A64B)", titleEn: "Uk small (U+A64B)" },
    { label: "ѿ", insert: "ѿ", title: "От (U+047F)", titleEn: "Ot small (U+047F)" },
    { label: "ѡ", insert: "ѡ", title: "Омега (U+0461)", titleEn: "Omega small (U+0461)" },
    { label: "ѧ", insert: "ѧ", title: "Юс малый (U+0467)", titleEn: "Little Yus small (U+0467)" },
    { label: "ꙗ", insert: "ꙗ", title: "Аз йотированный (U+A657)", titleEn: "Iotified A (U+A657)" },
    { label: "ѯ", insert: "ѯ", title: "Кси (U+046F)", titleEn: "Ksi small (U+046F)" },
    { label: "ѳ", insert: "ѳ", title: "Фита (U+0473)", titleEn: "Fita small (U+0473)" },
    { label: "ѵ", insert: "ѵ", title: "Ижица (U+0475)", titleEn: "Izhitsa small (U+0475)" },
    { label: "s", isSuperscript: true, insert: "\u02e2", title: "Выносное ˢ (U+02E2)", titleEn: "Modifier letter small s (U+02E2)" },
    { icon: "titlo", insert: "\u0483", title: "Титло (U+0483)", titleEn: "Titlo (U+0483)" },
    { label: "с", isSuperscript: true, insert: "\u2ded", title: "Выносная С (U+2DED)", titleEn: "Superscript S (U+2DED)" },
    { icon: "acute", insert: "\u0301", title: "Ударение (U+0301)", titleEn: "Acute stress (U+0301)" },
    { label: "ł", insert: "ł", title: "L со штрихом (U+0142)", titleEn: "L with stroke (U+0142)" },
    { label: "◊", insert: "◊", title: "Ромб / разделитель (U+25CA)", titleEn: "Lozenge / entry separator (U+25CA)" },
  ],
  "Греч.": [
    { label: "ἀ", insert: "ἀ", title: "Альфа с тонким придыханием (U+1F00)", titleEn: "Alpha with psili (U+1F00)" },
    { label: "ἁ", insert: "ἁ", title: "Альфа с густым придыханием (U+1F01)", titleEn: "Alpha with dasia (U+1F01)" },
    { label: "ἐ", insert: "ἐ", title: "Эпсилон с тонким (U+1F10)", titleEn: "Epsilon with psili (U+1F10)" },
    { label: "ἡ", insert: "ἡ", title: "Эта с густым (U+1F21)", titleEn: "Eta with dasia (U+1F21)" },
    { label: "ῖ", insert: "ῖ", title: "Йота с облечённым (U+1FD6)", titleEn: "Iota with perispomeni (U+1FD6)" },
    { label: "ῦ", insert: "ῦ", title: "Ипсилон с облечённым (U+1FE6)", titleEn: "Upsilon with perispomeni (U+1FE6)" },
    { label: "ῶ", insert: "ῶ", title: "Омега с облечённым (U+1FF6)", titleEn: "Omega with perispomeni (U+1FF6)" },
    { label: "ῥ", insert: "ῥ", title: "Ро с густым придыханием (U+1FE5)", titleEn: "Rho with dasia (U+1FE5)" },
    { label: "ϑ", insert: "ϑ", title: "Тета курсивная (U+03D1)", titleEn: "Theta symbol (U+03D1)" },
    { label: "ς", insert: "ς", title: "Сигма конечная (U+03C2)", titleEn: "Final sigma (U+03C2)" },
    { icon: "dasia_gr", insert: "\u0314", title: "Дасия / густое придыхание (U+0314)", titleEn: "Dasia / rough breathing (U+0314)" },
    { icon: "psili_gr", insert: "\u0313", title: "Псили / тонкое придыхание (U+0313)", titleEn: "Psili / smooth breathing (U+0313)" },
    { icon: "perispomeni_gr", insert: "\u0342", title: "Периспомена (U+0342)", titleEn: "Perispomeni (U+0342)" },
    { icon: "iota_sub_gr", insert: "\u0345", title: "Подписная йота (U+0345)", titleEn: "Iota subscript (U+0345)" },
  ],
  "Типикон": [
    { label: "\u{1F540}", insert: "\u{1F540}", title: "Всенощное бдение (U+1F540)", titleEn: "All-Night Vigil — circled cross pommee (U+1F540)" },
    { label: "\u{1F541}", insert: "\u{1F541}", title: "Полиелей (U+1F541)", titleEn: "Polyeleos — cross pommee with half-circle (U+1F541)" },
    { label: "\u{1F542}", insert: "\u{1F542}", title: "Великое славословие (U+1F542)", titleEn: "Great Doxology — cross pommee (U+1F542)" },
    { label: "\u{1F543}", insert: "\u{1F543}", title: "Шестеричная служба (U+1F543)", titleEn: "Six-Stichera — notched left semicircle (U+1F543)" },
    { label: "\u{1F544}", insert: "\u{1F544}", title: "Вседневная / без знака (U+1F544)", titleEn: "Daily service — notched right semicircle (U+1F544)" },
    { label: "\u{1F545}", insert: "\u{1F545}", title: "Марковы главы (U+1F545)", titleEn: "Mark's chapters (U+1F545)" },
    { label: "—", insert: "—", title: "Длинное тире (U+2014)", titleEn: "Em dash (U+2014)" },
    { label: "–", insert: "–", title: "Короткое тире (U+2013)", titleEn: "En dash (U+2013)" },
    { label: "…", insert: "…", title: "Многоточие (U+2026)", titleEn: "Horizontal ellipsis (U+2026)" },
    { label: "’", insert: "’", title: "Апостроф типографский (U+2019)", titleEn: "Right single quote / apostrophe (U+2019)" },
    { label: "“", insert: "“", title: "Открывающая кавычка (U+201C)", titleEn: "Left double quotation mark (U+201C)" },
    { label: "”", insert: "”", title: "Закрывающая кавычка (U+201D)", titleEn: "Right double quotation mark (U+201D)" },
    { label: "†", insert: "†", title: "Крест / даггер (U+2020)", titleEn: "Dagger (U+2020)" },
    { label: "‡", insert: "‡", title: "Двойной крест (U+2021)", titleEn: "Double dagger (U+2021)" },
    { label: "§", insert: "§", title: "Параграф (U+00A7)", titleEn: "Section sign (U+00A7)" },
    { label: "æ", insert: "æ", title: "Лигатура æ (U+00E6)", titleEn: "Latin small letter ae (U+00E6)" },
    { label: "Æ", insert: "Æ", title: "Лигатура Æ (U+00C6)", titleEn: "Latin capital letter AE (U+00C6)" },
    { label: "œ", insert: "œ", title: "Лигатура œ (U+0153)", titleEn: "Latin small ligature oe (U+0153)" },
    { label: "Œ", insert: "Œ", title: "Лигатура Œ (U+0152)", titleEn: "Latin capital ligature OE (U+0152)" },
    { label: "ï", insert: "ï", title: "i с тремой (U+00EF)", titleEn: "Latin small letter i with diaeresis (U+00EF)" },
    { label: "ë", insert: "ë", title: "e с тремой (U+00EB)", titleEn: "Latin small letter e with diaeresis (U+00EB)" },
    { label: "é", insert: "é", title: "e с акутом (U+00E9)", titleEn: "Latin small letter e with acute (U+00E9)" },
  ],
};

const TABS = Object.keys(PALETTE_GROUPS);

const TAB_LABELS_EN: Record<string, string> = {
  "ЦС / СК": "CS / Early",
  "Титла и знаки": "Titlos & Marks",
  Выносные: "Superscripts",
  "Дорев.": "Pre-1918",
  "Бел./Ист.": "Bel./Hist.",
  "Греч.": "Greek",
  "Типикон": "Typikon",
};

function defaultTabForProfile(profile?: string): string {
  if (profile === "polytonic") return "Греч.";
  if (profile === "pre-1918") return "Дорев.";
  if (profile === "belarusian-hist") return "Бел./Ист.";
  if (profile === "en-liturgical") return "Типикон";
  return "ЦС / СК";
}

interface GraphemePaletteProps {
  scriptProfile?: string;
  lang?: LangCode;
  compact?: boolean;
  onInsert: (snippet: string) => void;
}

export function GraphemePalette({ scriptProfile, lang = "en", compact = false, onInsert }: GraphemePaletteProps) {
  const [activeTab, setActiveTab] = useState<string>(() => defaultTabForProfile(scriptProfile));
  const [profileItems, setProfileItems] = useState<GraphemeItem[]>([]);
  const t = useMemo(() => getMessages(lang), [lang]);

  useEffect(() => {
    setActiveTab(defaultTabForProfile(scriptProfile));
  }, [scriptProfile]);

  useEffect(() => {
    let cancelled = false;
    fetch(apiUrl("/api/project/domain-profile"))
      .then((res) => (res.ok ? res.json() : null))
      .then((prof: DomainProfileResponse | null) => {
        if (cancelled || !prof?.palette?.length) {
          if (!cancelled) setProfileItems([]);
          return;
        }
        const seen = new Set<string>();
        const merged: GraphemeItem[] = [];
        for (const grp of prof.palette) {
          for (const ch of grp.chars ?? []) {
            if (!ch.char || seen.has(ch.char)) continue;
            seen.add(ch.char);
            const isCombiningMark = /^\p{Mn}/u.test(ch.char);
            merged.push({
              label: isCombiningMark ? `\u25cc${ch.char}` : ch.char,
              insert: ch.char,
              title: ch.label || ch.char,
              titleEn: ch.label || ch.char,
            });
          }
        }
        setProfileItems(merged);
      })
      .catch(() => {
        if (!cancelled) setProfileItems([]);
      });
    return () => {
      cancelled = true;
    };
  }, [scriptProfile]);

  const tabs = useMemo(
    () => (profileItems.length > 0 ? [...TABS, "__profile__"] : TABS),
    [profileItems.length]
  );

  const items = activeTab === "__profile__" ? profileItems : (PALETTE_GROUPS[activeTab] ?? []);

  return (
    <div className={compact ? "grapheme-palette grapheme-palette-compact" : "grapheme-palette"}>
      <div className="palette-tabs">
        {tabs.map((tab) => (
          <button
            key={tab}
            type="button"
            className={tab === activeTab ? "palette-tab active" : "palette-tab"}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => setActiveTab(tab)}
          >
            {tab === "__profile__"
              ? t.paletteProfileTab
              : lang === "en"
                ? (TAB_LABELS_EN[tab] ?? tab)
                : tab}
          </button>
        ))}
      </div>
      <div
        className={
          activeTab === "Греч."
            ? "palette-grid palette-grid-greek"
            : activeTab === "Типикон"
              ? "palette-grid palette-grid-typikon"
              : "palette-grid"
        }
      >
        {items.map((item) => (
          <button
            key={`${activeTab}-${item.title}`}
            type="button"
            className={
              item.isSuperscript
                ? "glyph-btn glyph-btn-sup archival-text"
                : "glyph-btn archival-text"
            }
            data-tooltip={lang === "en" ? item.titleEn : item.title}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => onInsert(item.insert)}
          >
            {item.icon ? <GlyphMarkSvg kind={item.icon} /> : item.label}
          </button>
        ))}
      </div>
    </div>
  );
}
