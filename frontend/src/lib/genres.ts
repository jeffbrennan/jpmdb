import type { WatchEntry } from '$lib/types';

const TV = 'M7 1l5 5 5-5 1.500 1.500L15 6h8v16H1V6h8L5.500 2.500zM4 9v10h12V9zM18 10h2.500v2.500H18zM18 14h2.500v2.500H18z';
const NOTE = 'M8 3l13-2v16a4 3.500 0 1 1-3-3.400V7l-7 1v11a4 3.500 0 1 1-3-3.400z';
const BALACLAVA = 'M12 1C5 1 2.500 6 2.500 11c0 4 1.500 6 2.500 8l-1 4h16l-1-4c1-2 2.500-4 2.500-8 0-5-2.500-10-9.500-10zM7 7.500h10a3 3 0 0 1 0 6H7a3 3 0 0 1 0-6zM8.700 9a1.500 1.500 0 1 0 0 3 1.500 1.500 0 0 0 0-3zM15.300 9a1.500 1.500 0 1 0 0 3 1.500 1.500 0 0 0 0-3zM10 16h4a1.100 1.100 0 0 1 0 2.200h-4a1.100 1.100 0 0 1 0-2.200z';

/**
 * 24x24 cut-paper icons, drawn with fill-rule evenodd. Listed from most to least telling:
 * IMDb sorts genres alphabetically, so a title's own order says nothing about what it mainly is.
 */
const ICONS: Record<string, string> = {
	// Ghost
	Horror: 'M4 23V11C4-3 20-3 20 11v12l-4-3-4 3-4-3zM8 8v5h3V8zM13 8v5h3V8z',
	// Cowboy hat
	Western: 'M7 13C7 3 9 2 12 4c3-2 5-1 5 9zM0 12c3 2 4 3 6 3h12c2 0 3-1 6-3-1 6-5 8-12 8S1 18 0 12z',
	// Helmet
	War: 'M2 15C2 0 22 0 22 15zM0 16.500h24v3H0zM6 20.500h3c1 2 5 2 6 0h3c-2 4-10 4-12 0z',
	Musical: NOTE,
	Music: NOTE,
	// Trophy
	Sport: 'M6 1h12v3h5c0 6-3 8-6 8.500-1 2-2 3-3.500 3.500v3H18v4H6v-4h4.500v-3C9 15.500 8 14.500 7 12.500 4 12 1 10 1 4h5zM3.500 6.500c.3 2 1.300 3 2.700 3.500L6 6.500zM20.500 6.500H18l-.2 3.500c1.400-.5 2.400-1.500 2.700-3.500z',
	// Movie camera
	Documentary: 'M2 8h14v11H2zM17 12l5-3v9l-5-3zM6 2a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM13 3a2.500 2.500 0 1 0 0 5 2.500 2.500 0 0 0 0-5z',
	// Paintbrush
	Animation: 'M19.500 1.300c2-1.300 4.500 1 3.200 3.200L14 15.500 8.500 10zM7.300 11.300l5.400 5.400c.3 5.300-5 7.300-12.200 5.800 3-1.200 2-3.500 2.700-6.500.6-2.700 2.100-4.300 4.100-4.700z',
	// Flying saucer
	'Sci-Fi': 'M6.500 9C6.500 1 17.500 1 17.500 9zM1 13.500c0-2 4-3.500 11-3.500s11 1.500 11 3.500-5 4-11 4-11-2-11-4zM5.500 12.500v2H8v-2zM10.700 13v2h2.600v-2zM16 12.500v2h2.500v-2zM6 18.500h3L7 23H4zM15 18.500h3l2 4.500h-3z',
	// Wizard hat
	Fantasy: 'M15 1L6.500 16h11zM1 19.500C4 17 8 17.500 12 17.500s8-.5 11 2c-6 4.500-16 4.500-22 0z',
	// Magnifying glass
	Mystery: 'M10 2a8 8 0 1 0 4.600 14.500L20 22l3-3-5.500-5.400A8 8 0 0 0 10 2zM10 5.500a4.500 4.500 0 1 1 0 9 4.500 4.500 0 0 1 0-9z',
	// Heart
	Romance: 'M12 22C-6 11 3-3 12 6c9-9 18 5 0 16z',
	// Balaclava
	'Film-Noir': BALACLAVA,
	Crime: BALACLAVA,
	// Eye
	Thriller: 'M1 12C6 3 18 3 23 12 18 21 6 21 1 12zM12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10z',
	// Columns
	History: 'M12 1l11 6v2H1V7zM3 11h4v8H3zM10 11h4v8h-4zM17 11h4v8h-4zM1 20h22v3H1z',
	// Portrait
	Biography: 'M12 1a5.500 5.500 0 1 0 0 11 5.500 5.500 0 0 0 0-11zM2 23c0-13 20-13 20 0z',
	// Mountains
	Adventure: 'M1 21L9 5l5 9 3-5 6 12zM18 2a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
	// Lightning bolt
	Action: 'M14 0L3 14h7l-3 10L21 9h-8z',
	// House
	Family: 'M12 1l11 10h-3v12h-6v-7h-4v7H4V11H1z',
	// Microphone
	'Talk-Show': 'M12 1a4.500 4.500 0 0 0-4.500 4.500v6a4.500 4.500 0 0 0 9 0v-6A4.500 4.500 0 0 0 12 1zM4 11h2.500c0 8 11 8 11 0H20c0 5-3 7-6.500 7.700V21H17v2H7v-2h3.500v-2.300C7 18 4 16 4 11z',
	News: TV,
	'Reality-TV': TV,
	'Game-Show': TV,
	// Smiling mask
	Comedy: 'M1.500 3c7 2.500 14 2.500 21 0 1 11-2 19-10.500 20.500C3.500 22 .5 14 1.500 3zM5 10.500c1-3 4.500-3 5.500 0zM13.500 10.500c1-3 4.500-3 5.500 0zM5 13.500h14c-1 7.500-13 7.500-14 0z',
	// Frowning mask
	Drama: 'M1.500 3c7 2.500 14 2.500 21 0 1 11-2 19-10.500 20.500C3.500 22 .5 14 1.500 3zM5 11.500l5.500-3v3zM19 11.500l-5.500-3v3zM6.500 19.500c0-7 11-7 11 0-3-2.500-8-2.500-11 0z'
};
const ORDER = Object.keys(ICONS);

export const genreIcon = (genre: string) => ICONS[genre] ?? TV;

/** Genres with the most telling one first. */
export function rankGenres(e: WatchEntry): string[] {
	// IMDb files many stand-up specials as documentaries
	const standUp = e.format === 'Special' && e.genres.includes('Comedy');
	const place = (g: string) => (standUp && g === 'Comedy' ? -1 : ORDER.indexOf(g) + 1 || ORDER.length + 1);
	return [...e.genres].sort((a, b) => place(a) - place(b));
}
