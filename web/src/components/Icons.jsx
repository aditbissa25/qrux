// Inline stroke icons (1.6px), drawn for Qrux. No icon font, no emoji.
const S = ({ children, size = 18, sw = 1.6, ...rest }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={sw} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false" {...rest}>
    {children}
  </svg>
);

export const Icon = {
  lens: (p) => (
    <S {...p}>
      <circle cx="10.5" cy="10.5" r="6.5" />
      <path d="M15.2 15.2 20 20" />
      <path d="M7.5 10.5h6" />
    </S>
  ),
  audit: (p) => (
    <S {...p}>
      <path d="M6 3.5h9l3.5 3.5v13.5H6z" />
      <path d="M14.5 3.5V7h4" />
      <path d="M9 11.5h6M9 15h4" />
      <path d="m8.6 18.6 1.2 1.2 2.3-2.5" />
    </S>
  ),
  shift: (p) => (
    <S {...p}>
      <path d="M4 8h12l-3-3M20 16H8l3 3" />
    </S>
  ),
  blueprint: (p) => (
    <S {...p}>
      <rect x="4" y="4" width="16" height="16" rx="2" />
      <path d="M4 9.5h16M9.5 9.5V20" />
      <path d="M12.5 13h4.5M12.5 16.5h3" />
    </S>
  ),
  teach: (p) => (
    <S {...p}>
      <path d="M4 18.5 9 6l5 12.5" />
      <path d="M5.8 14h6.4" />
      <path d="m15 13.5 2 2 3.5-4" />
    </S>
  ),
  grammar: (p) => (
    <S {...p}>
      <circle cx="12" cy="5" r="1.6" />
      <circle cx="6" cy="12.5" r="1.6" />
      <circle cx="18" cy="12.5" r="1.6" />
      <path d="M10.9 6.2 7.1 11.3M13.1 6.2l3.8 5.1M6 14.1V19M18 14.1V19M15.5 19h5M3.5 19h5" />
    </S>
  ),
  lab: (p) => (
    <S {...p}>
      <path d="M4 20h16" />
      <path d="M6.5 20v-6M11 20V8M15.5 20v-9M20 20V4" />
    </S>
  ),
  corpus: (p) => (
    <S {...p}>
      <path d="M4.5 5.5c0-1 3.4-2 7.5-2s7.5 1 7.5 2-3.4 2-7.5 2-7.5-1-7.5-2Z" />
      <path d="M4.5 5.5v13c0 1 3.4 2 7.5 2s7.5-1 7.5-2v-13" />
      <path d="M4.5 12c0 1 3.4 2 7.5 2s7.5-1 7.5-2" />
    </S>
  ),
  how: (p) => (
    <S {...p}>
      <circle cx="5" cy="6" r="2" />
      <circle cx="19" cy="18" r="2" />
      <path d="M7 6h6.5a3.5 3.5 0 0 1 0 7h-3a3.5 3.5 0 0 0 0 7H17" />
    </S>
  ),
  search: (p) => (
    <S {...p}>
      <circle cx="11" cy="11" r="6.5" />
      <path d="m16 16 4 4" />
    </S>
  ),
  sun: (p) => (
    <S {...p}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4" />
    </S>
  ),
  moon: (p) => (
    <S {...p}>
      <path d="M19.5 14.5A8 8 0 0 1 9.5 4.5a8 8 0 1 0 10 10Z" />
    </S>
  ),
  dice: (p) => (
    <S {...p}>
      <rect x="4" y="4" width="16" height="16" rx="3.5" />
      <circle cx="9" cy="9" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="15" cy="15" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="15" cy="9" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="9" cy="15" r="0.9" fill="currentColor" stroke="none" />
    </S>
  ),
  check: (p) => (
    <S {...p}>
      <path d="m5 12.5 4.5 4.5L19 7.5" />
    </S>
  ),
  cross: (p) => (
    <S {...p}>
      <path d="M6 6l12 12M18 6 6 18" />
    </S>
  ),
  copy: (p) => (
    <S {...p}>
      <rect x="8.5" y="8.5" width="11" height="11" rx="2" />
      <path d="M15.5 8.5V6a1.5 1.5 0 0 0-1.5-1.5H6A1.5 1.5 0 0 0 4.5 6v8A1.5 1.5 0 0 0 6 15.5h2.5" />
    </S>
  ),
  download: (p) => (
    <S {...p}>
      <path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14" />
    </S>
  ),
  upload: (p) => (
    <S {...p}>
      <path d="M12 15V4M7.5 8.5 12 4l4.5 4.5M5 19.5h14" />
    </S>
  ),
  menu: (p) => (
    <S {...p}>
      <path d="M4 7h16M4 12h16M4 17h10" />
    </S>
  ),
  arrowRight: (p) => (
    <S {...p}>
      <path d="M5 12h14M13 6l6 6-6 6" />
    </S>
  ),
  chevron: (p) => (
    <S {...p}>
      <path d="m9 6 6 6-6 6" />
    </S>
  ),
  reset: (p) => (
    <S {...p}>
      <path d="M4.5 12a7.5 7.5 0 1 0 2.2-5.3L4.5 9" />
      <path d="M4.5 4.5V9H9" />
    </S>
  ),
  play: (p) => (
    <S {...p}>
      <path d="M7 5v14l12-7z" />
    </S>
  ),
  python: (p) => (
    <S {...p}>
      <path d="M12 3.5c-4 0-4 1.6-4 3V9h4.5" />
      <path d="M8 9H5.5c-1.6 0-2 1.6-2 3.5s.4 3.5 2 3.5H8" />
      <path d="M12 20.5c4 0 4-1.6 4-3V15h-4.5" />
      <path d="M16 15h2.5c1.6 0 2-1.6 2-3.5S20.1 8 18.5 8H16" />
      <path d="M8 9v6M16 8v7" />
    </S>
  ),
  file: (p) => (
    <S {...p}>
      <path d="M6.5 3.5h7.5l4 4v13h-11.5z" />
      <path d="M13.5 3.5V8h4.5" />
    </S>
  ),
  warn: (p) => (
    <S {...p}>
      <path d="M12 4 2.8 19.5h18.4Z" />
      <path d="M12 10v4.5M12 17.2v.1" />
    </S>
  ),
  info: (p) => (
    <S {...p}>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 11v5.5M12 7.8v.1" />
    </S>
  ),
  close: (p) => (
    <S {...p}>
      <path d="M6 6l12 12M18 6 6 18" />
    </S>
  ),
  collapse: (p) => (
    <S {...p}>
      <path d="M12 5 5 18h14z" />
    </S>
  ),
};

// Category glyphs: a second encoding beside colour, so meaning never rests on hue alone.
//   definition  — a term pinned between two rules (“equals”)
//   explanation — a cause-and-effect chain
//   comparison  — two overlapping discs
//   application — a target being hit
export function CatGlyph({ label, size = 14, sw = 1.8 }) {
  const common = { width: size, height: size, viewBox: '0 0 16 16', fill: 'none', stroke: 'currentColor', strokeWidth: sw, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true, focusable: 'false' };
  switch (label) {
    case 'definition':
      return (
        <svg {...common}>
          <path d="M3 5.5h10M3 10.5h10" />
        </svg>
      );
    case 'explanation':
      return (
        <svg {...common}>
          <circle cx="3.5" cy="8" r="1.6" />
          <path d="M5.5 8h3.2M7.2 6.2 9 8l-1.8 1.8" />
          <circle cx="12.5" cy="8" r="1.6" />
        </svg>
      );
    case 'comparison':
      return (
        <svg {...common}>
          <circle cx="6" cy="8" r="3.8" />
          <circle cx="10" cy="8" r="3.8" />
        </svg>
      );
    case 'application':
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="5" />
          <circle cx="8" cy="8" r="1.4" fill="currentColor" stroke="none" />
        </svg>
      );
    default:
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="4" />
        </svg>
      );
  }
}
