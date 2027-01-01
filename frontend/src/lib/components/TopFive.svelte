<script lang="ts">
	import { reveal } from '$lib/actions/reveal';
	import { fmtRating, jpmdb } from '$lib/data';
	import { detail } from '$lib/detail.svelte';
	import { jitter, watches } from '$lib/stats';

	const top = jpmdb.meta.top_latest.flatMap((t) => watches.find((e) => e.id === t.id) ?? []);
	const sunRays = Array.from({ length: 20 }, (_, i) => i * 18);
	const irisLines = Array.from({ length: 48 }, (_, i) => i * 7.5);
	const holdovers = [
		{ x: 66, k: 1, coat: '#6b3a2e' },
		{ x: 82, k: 0.88, coat: '#3b50f5' },
		{ x: 126, k: 0.94, coat: '#0e5a46' }
	];
	const flakes = Array.from({ length: 26 }, (_, i) => ({
		x: jitter(i) * 200,
		y: jitter(i + 50) * 280,
		r: 1.5 + jitter(i + 90) * 2.5
	}));
</script>

<!-- Original poster art for this year's five, keyed by IMDb id -->
{#snippet art(id: string)}
	{#if id === 'tt45368240'}
		<!-- One oversized eye in flat rings, with a drop of blood for the Theranos story -->
		<rect width="200" height="280" fill="#21103d" />
		<path d="M-120 140Q100-150 320 140 100 430-120 140Z" fill="#8c2c62" />
		<path d="M-95 140Q100-95 295 140 100 375-95 140Z" fill="#c2185b" />
		<path d="M-70 140Q100-45 270 140 100 325-70 140Z" fill="#ffa6cf" />
		<clipPath id="eye-shape"><path d="M-46 140Q100 0 246 140 100 280-46 140Z" /></clipPath>
		<g clip-path="url(#eye-shape)">
			<rect width="200" height="280" fill="#fffdf5" />
			<g class="look">
				<circle cx="100" cy="140" r="80" fill="#2236c9" />
				<circle cx="100" cy="140" r="71" fill="#3b50f5" />
				{#each irisLines as a, i}
					<path d="M100 {i % 2 ? 78 : 86}V100" stroke="#8fa0ff" stroke-width="2.5" stroke-linecap="round" transform="rotate({a} 100 140)" />
				{/each}
				<circle cx="100" cy="140" r="35" fill="#21103d" />
				<path d="M100 115c7 13 16 20 16 31a16 16 0 0 1-32 0c0-11 9-18 16-31Z" fill="#c2185b" />
				<path d="M91 146a9 9 0 0 0 7 9" fill="none" stroke="#ffa6cf" stroke-width="3" stroke-linecap="round" />
			</g>
		</g>
	{:else if id === 'tt35298123'}
		<!-- Little Death: vent box for a head, white coverall, double-ended spear, rising from the lake -->
		<rect width="200" height="280" fill="#21103d" />
		<circle cx="96" cy="98" r="64" fill="#ffc928" />
		{#each [-4, 22, 48, 150, 176, 204] as x, i}
			<path d="M{x} {112 + (i % 3) * 16}L{x + 26} 216H{x - 26}Z" fill="#0e5a46" />
		{/each}
		<g class="surface">
			<path d="M84 116h26v12q22 2 26 14l-4 120H70l-4-120q2-12 18-14Z" fill="#f1edff" />
			<path d="M70 132Q50 142 46 172l12 10q16-4 20-22Z" fill="#f1edff" />
			<path d="M124 136l-4-12q8-12 20-7 25 20 23 42-14 12-35 2Z" fill="#f1edff" />
			<path d="M98 128l1 110M78 160l-3 54M122 166l5 50M84 190l10 16M116 184l-9 14M140 128q9 14 8 27M60 148q-4 12-3 22" fill="none" stroke="#b3a6ec" stroke-width="2.500" stroke-linecap="round" />

			<rect x="64" y="60" width="64" height="62" rx="2" fill="#8d9be0" />
			<path d="M72 68h48v46H72Z" fill="#4d55a0" />
			<path d="M120 68v46l-14-15V80Z" fill="#c3ccff" />
			<path d="M72 114h48l-14-15H86Z" fill="#6b75c4" />
			<path d="M80 75h32v31H80Z" fill="none" stroke="#21103d" stroke-width="1.500" />
			<path d="M86 80h20v19H86Z" fill="#21103d" />
			{#each [[68, 64], [96, 64], [124, 64], [68, 91], [124, 91], [68, 118], [96, 118], [124, 118]] as [cx, cy]}
				<circle {cx} {cy} r="1.500" fill="#21103d" />
			{/each}

			<g transform="translate(54,174) rotate(-37)">
				<path d="M-34 0H140" stroke="#21103d" stroke-width="9" />
				<path d="M-34 0H140" stroke="#8d6fc9" stroke-width="5" />
				<g fill="#c3ccff" stroke="#21103d" stroke-width="2" stroke-linejoin="round">
					<path d="M166 0l-32-9 4 9-4 9Z" /><path d="M122-9h11l-4 9 4 9h-11l4-9Z" />
					<path d="M-58 0l28-8-4 8 4 8Z" /><path d="M-16-8h-10l4 8-4 8h10l-4-8Z" />
				</g>
			</g>
			<circle cx="54" cy="174" r="8.500" fill="#c2185b" /><circle cx="128" cy="118" r="8.500" fill="#c2185b" />
		</g>
		<rect y="214" width="200" height="66" fill="#35207a" />
		<path d="M60 230h72M40 246h46M108 246h52M76 262h54" stroke="#ffc928" stroke-width="4" stroke-linecap="round" class="glint" />
		<ellipse cx="100" cy="217" rx="58" ry="5" fill="none" stroke="#fffdf5" stroke-width="3" class="ripple" />
	{:else if id === 'tt27502227'}
		<!-- One person in an empty theater, watching the closed cinema as it was. The old audience fades in and out. -->
		{#snippet row(y: number, offset: number)}
			{#each [0, 1, 2, 3, 4] as c}
				<g transform="translate({c * 50 + offset},{y})">
					<path d="M-22 70V14Q-22-4 0-4T22 14V70Z" fill="#8c2c62" />
					<path d="M0-4Q22-4 22 14V70H0Z" fill="#5f1c48" />
					<path d="M-22 70V14Q-22-4 0-4T22 14V70Z" fill="none" stroke="#21103d" stroke-width="2.5" />
					<path d="M-15 10Q-12 2 0 2T15 10" fill="none" stroke="#d9a441" stroke-width="1.5" stroke-linecap="round" />
				</g>
			{/each}
		{/snippet}
		{#snippet past(x: number, y: number, hat: boolean, late: boolean)}
			<g class={['past', late && 'late']} transform="translate({x},{y})" fill="#fbe6ae">
				<path d="M-17 26Q-17 6-4 4V-2H4V4Q17 6 17 26Z" /><ellipse cy="-9" rx="8.5" ry="10" />
				{#if hat}<path d="M-15-12q0-2 3-2h3v-6q0-5 5-5h8q5 0 5 5v6h3q3 0 3 2t-3 2h-24q-3 0-3-2Z" />{:else}<circle cx="6" cy="-18" r="5.5" />{/if}
			</g>
		{/snippet}
		<rect width="200" height="280" fill="#0a2f2b" />
		<path d="M0 0H200V280H0Z" fill="#0e4238" /><ellipse cx="100" cy="118" rx="128" ry="112" fill="#14574a" /><ellipse cx="100" cy="118" rx="104" ry="88" fill="#1d6f5d" />
		<!-- The screen -->
		<g stroke="#21103d" stroke-width="2.5" stroke-linejoin="round">
			<path d="M18 50H182V172H18Z" fill="#21103d" />
			<g class="beam">
				<path d="M24 56H176V166H24Z" fill="#f0c766" stroke="none" />
				<circle cx="58" cy="82" r="13" fill="#fbe6ae" stroke="none" />
				<path d="M24 122h20V104h14v62H24ZM142 166v-54h16v-10h18v64Z" fill="#d9a441" stroke="none" />
				<g stroke-width="1.8" stroke="#4a2a33">
					<path d="M50 166V102H64V92H78V82H122V92H136V102H150V166Z" fill="#b9743f" />
					<path d="M100 83h21v10h14v10h14v62h-49Z" fill="#8c4f36" stroke="none" />
					<path d="M90 130V68Q100 58 110 68V130Z" fill="#fbe6ae" /><path d="M100 64q5 0 9 5v60h-9Z" fill="#e3bd75" stroke="none" />
					{#each [58, 70, 122, 134] as x}<path d="M{x} 124v-11q4-7 8 0v11Z" fill="#4a2a33" stroke="none" />{/each}
					<path d="M44 130H156V143H44Z" fill="#fbe6ae" /><path d="M100 131h55v11h-55Z" fill="#e3bd75" stroke="none" />
					<path d="M56 145h24v21H56ZM88 145h24v21H88ZM120 145h24v21h-24Z" fill="#6b3a2e" />
					<path d="M57 149h22M57 153h22M57 157h22M57 161h22M89 149h22M89 153h22M89 157h22M89 161h22M121 149h22M121 153h22M121 157h22M121 161h22" stroke-width="1" />
				</g>
				<g fill="#4a2a33" stroke="none" font-family="Gabarito, sans-serif" font-weight="800" font-size="10" text-anchor="middle">
					{#each 'CINEMA'.split('') as l, i}<text style:fill="#4a2a33" x="100" y={77 + i * 9.6}>{l}</text>{/each}
				</g>
				<path d="M52 136.500h9M66 136.500h5M88 136.500h4M128 136.500h11" stroke="#4a2a33" stroke-width="3" />
			</g>
		</g>
		{@render past(25, 178, true, false)}{@render past(125, 178, false, true)}{@render past(175, 178, true, false)}
		{@render row(190, -25)}
		{@render past(50, 211, false, true)}{@render past(150, 211, true, false)}
		<!-- The one person still here -->
		<g stroke="#21103d" stroke-width="2.500" stroke-linejoin="round">
			<path d="M79 242Q79 212 95 209V201h10v8q16 3 16 33Z" fill="#3b50f5" /><path d="M100 209h5q15 3 15 32h-20Z" fill="#2236a8" stroke="none" />
			<path d="M88 192q0-15 12-15t12 15-12 15-12-15Z" fill="#4a2a33" />
		</g>
		<path d="M89 188q2-9 11-9.500 9 .5 11 9.500M81 226q3-12 13-15M119 226q-3-12-13-15" fill="none" stroke="#f0c766" stroke-width="1.800" stroke-linecap="round" />
		{@render row(224, 0)}
		{@render row(260, -25)}
	{:else if id === 'tt0058006'}
		<!-- After the film's own posters: pinwheel sun, upturned hat with coins, sword down the face -->
		{#snippet pinwheel()}
			<g transform="translate(100,116)"><g class="spin">
				{#each sunRays as a, i}
					<path d="M-9-54C-7-74 4-88 24-94 13-80 10-68 9-54Z" transform="rotate({a})" fill={i % 2 ? '#c2185b' : '#ffc928'} />
				{/each}
			</g></g>
		{/snippet}
		<rect width="200" height="280" fill="#d92d20" />
		{@render pinwheel()}
		<circle cx="100" cy="116" r="57" fill="#fffdf5" />
		<!-- Hair -->
		<path d="M70 84Q52 108 58 126 46 138 54 150 48 164 62 172L82 178H120L140 172Q152 162 146 150 154 138 142 126 148 108 130 84Z" fill="#21103d" />
		<path d="M64 118q-6 12 0 22t-2 20M136 118q6 12 0 22t2 20" fill="none" stroke="#6b5a72" stroke-width="2" stroke-linecap="round" />
		<!-- Coat, with the sun showing through -->
		<clipPath id="coat"><path d="M28 290Q26 196 46 178 62 168 84 164L100 190 116 164Q138 168 154 178 174 196 172 290Z" /></clipPath>
		<g clip-path="url(#coat)">
			<rect y="150" width="200" height="130" fill="#5c0f26" />
			<g opacity="0.55">{@render pinwheel()}</g>
			<path d="M84 160L58 172 92 236 100 200 108 236 142 172 116 160 100 192Z" fill="#21103d" />
			<path d="M44 222Q52 250 48 284M156 222Q148 250 152 284" fill="none" stroke="#21103d" stroke-width="3" />
		</g>
		<!-- Face, half in shadow -->
		<path d="M84 148h32v20l-16 20-16-20Z" fill="#8f6f66" />
		<path d="M76 98h48v32q-2 30-24 34-22-4-24-34Z" fill="#dcbfae" />
		<path d="M100 98h24v32q-2 30-24 34Z" fill="#a98678" />
		<path d="M76 128q4 12 12 11 12-5 24 0 8 1 12-11 2 34-24 42-26-8-24-42Z" fill="#21103d" />
		<path d="M91 148q9-3 18 0-9 5-18 0Z" fill="#c98d80" />
		<path d="M79 115q8-5 15 0M106 115q7-5 15 0" fill="none" stroke="#21103d" stroke-width="4" stroke-linecap="round" />
		<path d="M81 122q6-4 12 0-6 4-12 0ZM107 122q6-4 12 0-6 4-12 0Z" fill="#fffdf5" />
		<circle cx="87.500" cy="121.700" r="2.300" fill="#21103d" /><circle cx="112.500" cy="121.700" r="2.300" fill="#21103d" />
		<!-- Hat -->
		<path d="M38 104C42 40 158 40 162 104 142 92 122 88 100 88S58 92 38 104Z" fill="#21103d" />
		<path d="M50 90C62 48 138 48 150 90M62 84C74 58 126 58 138 84M75 81C84 68 116 68 125 81" fill="none" stroke="#6b5a72" stroke-width="1.500" />
		<path d="M72 92q28-7 56 0v11q-28-6-56 0Z" fill="#6b3a2e" />
		{#each [[72, 103], [80.5, 101.5], [89, 100.5], [111, 100.5], [119.5, 101.5], [128, 103]] as [cx, cy]}
			<circle {cx} {cy} r="4" fill="#ffc928" stroke="#21103d" stroke-width="1.200" />
		{/each}
		<!-- Sword -->
		<path d="M95.500 92h9V240h-9Z" fill="#fffdf5" stroke="#21103d" stroke-width="1.500" />
		<path d="M100 93h4V240h-4Z" fill="#b9a9b4" />
		<path d="M94 92V52q0-4 2-6l1-8h6l1 8q2 2 2 6v40l3 5H91Z" fill="#ffc928" stroke="#21103d" stroke-width="2" stroke-linejoin="round" />
		<path d="M94 58h12M94 66h12M94 74h12M94 82h12" stroke="#21103d" stroke-width="2" />
		<!-- Fist and sleeve -->
		<path d="M40 290q8-42 38-50l10 32-8 18Z" fill="#5c0f26" stroke="#21103d" stroke-width="2.500" />
		<path d="M78 236q4-18 20-18h12q12 0 12 10 4 5 0 11 3 6-1 11 1 6-4 10-1 8-11 8H96q-16-2-18-16Z" fill="#dcbfae" stroke="#21103d" stroke-width="2.500" stroke-linejoin="round" />
		<path d="M98 231h22M98 242h23M98 253h20M98 226v32" fill="none" stroke="#21103d" stroke-width="2" stroke-linecap="round" />
	{:else if id === 'tt14849194'}
		<!-- Everyone stuck at school over the break, inside a snow globe -->
		<rect width="200" height="280" fill="#35207a" />
		<circle cx="100" cy="120" r="140" fill="#4d55a0" /><circle cx="100" cy="120" r="118" fill="#8d9be0" /><circle cx="100" cy="120" r="98" fill="#cfc2ff" />
		<!-- Base -->
		<g stroke="#21103d" stroke-width="2.500" stroke-linejoin="round">
			<path d="M46 180H154L168 244H32Z" fill="#8c4a32" /><path d="M100 180h54l14 64H100Z" fill="#6b3a2e" stroke="none" />
			<path d="M46 180H154L168 244H32Z" fill="none" />
			<path d="M24 242h152v16H24Z" fill="#8c4a32" /><path d="M100 243h75v14h-75Z" fill="#6b3a2e" stroke="none" />
			<path d="M72 212h56v20H72Z" fill="#ffc928" />
		</g>
		<path d="M80 219h40M86 225.500h28" stroke="#21103d" stroke-width="2" stroke-linecap="round" />
		<clipPath id="globe"><circle cx="100" cy="116" r="80" /></clipPath>
		<g clip-path="url(#globe)">
			<rect width="200" height="200" fill="#21103d" />
			<circle cx="146" cy="76" r="13" fill="#ffc928" /><circle cx="151" cy="72" r="11" fill="#21103d" />
			{#each [22, 42, 160, 180] as x, i}
				<path d="M{x} {92 + (i % 2) * 14}l9 18h-5l9 18h-5l13 40h-42l13-40h-5l9-18h-5Z" fill="#0e5a46" stroke="#21103d" stroke-width="1.500" />
				<path d="M{x} {92 + (i % 2) * 14}l6 12q-6 4-12 0Z" fill="#fffdf5" />
			{/each}
			<!-- School -->
			<g stroke="#21103d" stroke-width="2" stroke-linejoin="round">
				<path d="M48 116H152V172H48Z" fill="#c2185b" /><path d="M116 117h35v54h-35Z" fill="#8c2c62" stroke="none" />
				<path d="M42 118L56 98H144L158 118Z" fill="#fffdf5" /><path d="M116 99h27l13 18h-40Z" fill="#cfc2ff" stroke="none" />
				<path d="M84 172V86H116V172Z" fill="#e0407c" /><path d="M100 87h15v84h-15Z" fill="#a82058" stroke="none" />
				<path d="M88 86V66h24V86Z" fill="#fffdf5" /><path d="M100 67h11v18h-11Z" fill="#cfc2ff" stroke="none" />
				<path d="M84 67L100 40 116 67Z" fill="#8d9be0" /><path d="M100 43l14 23h-14Z" fill="#4d55a0" stroke="none" />
				<path d="M80 88h40" stroke-width="4" stroke-linecap="round" />
				<circle cx="100" cy="106" r="9" fill="#fffdf5" /><path d="M100 100.500v5.500l4 3" fill="none" stroke-linecap="round" />
				<path d="M92 172v-20q0-9 8-9t8 9v20Z" fill="#6b3a2e" /><path d="M100 143v29" />
				{#each [55, 69, 121, 135] as x}{#each [123, 145] as y}
					{@render pane(x, y, x === 121 && y === 145)}
				{/each}{/each}
			</g>
			<path d="M100 40V30M96 34h8" stroke="#ffc928" stroke-width="2" stroke-linecap="round" />
			<path d="M10 172Q60 156 100 168T190 166V210H10Z" fill="#fffdf5" /><path d="M100 168T190 166V210H84Q110 190 100 168Z" fill="#cfc2ff" />
			<!-- The three left behind -->
			{#each holdovers as { x, k, coat }}
				<g transform="translate({x},186) scale({k})" stroke="#21103d" stroke-width="1.500" stroke-linejoin="round">
					<path d="M-6 0L-5-15Q0-20 5-15L6 0Z" fill={coat} /><circle cy="-21" r="4.500" fill="#dcbfae" />
					<path d="M-5-22q0-6 5-6t5 6Z" fill="#c2185b" /><path d="M-4-16q4 3 8 0" fill="none" stroke="#ffc928" stroke-width="2.500" />
				</g>
			{/each}
			{#each [0, -280] as dy}<g class="snow" fill="#fffdf5">{#each flakes as f}<circle cx={f.x} cy={f.y + dy} r={f.r * 0.75} />{/each}</g>{/each}
		</g>
		<circle cx="100" cy="116" r="80" fill="none" stroke="#21103d" stroke-width="3" />
		<path d="M33 98Q40 66 68 50M78 45l5-2" fill="none" stroke="#fffdf5" stroke-width="5" stroke-linecap="round" />
		{#snippet pane(x: number, y: number, lit: boolean)}
			<path class={[lit && 'lit']} d="M{x} {y + 15}v-10q0-5 5-5t5 5v10Z" fill={lit ? '#ffc928' : '#21103d'} stroke-width="1.5" />
			<path d="M{x + 5} {y}v15M{x} {y + 7}h10" stroke={lit ? '#21103d' : '#8c2c62'} stroke-width="1" />
		{/snippet}
	{:else}
		<rect width="200" height="280" fill="#cfc2ff" /><circle cx="100" cy="140" r="60" fill="#ffc928" />
	{/if}
{/snippet}

<ol>
	{#each top as t, i}
		<li class={[(i === 0) && 'first']} {@attach reveal}>
			<button onclick={() => (detail.entry = t)}>
				<svg viewBox="0 0 200 280" aria-hidden="true">{@render art(t.tconst)}</svg>
				<span class="display score">{fmtRating(t.rating, t.rating === 10 ? 0 : 1)}</span>
				<span class="title"><b>{i + 1}</b> {t.title}</span>
			</button>
		</li>
	{/each}
</ol>

<style>
	ol {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 1.75rem 1rem;
	}
	.first {
		grid-column: 1 / -1;
	}
	li {
		opacity: 0;
		transform: translateY(50px) rotate(4deg);
		transition:
			opacity 300ms,
			transform 800ms var(--spring);
	}
	li:nth-child(even) {
		transform: translateY(50px) rotate(-4deg);
	}
	li:global(.is-visible) {
		opacity: 1;
		transform: none;
	}
	button {
		position: relative;
		display: block;
		width: 100%;
		text-align: left;
	}
	svg {
		width: 100%;
		overflow: hidden;
		border-radius: 4px;
	}
	.score {
		position: absolute;
		right: -0.4rem;
		top: -0.7rem;
		display: grid;
		place-items: center;
		width: 3.3rem;
		height: 3.3rem;
		border-radius: 50%;
		background: var(--butter);
		color: var(--grape);
		font-size: 1.35rem;
		transform: rotate(9deg);
	}
	.first .score {
		width: 5.2rem;
		height: 5.2rem;
		font-size: 2.5rem;
	}
	.title {
		display: block;
		margin-top: 0.6rem;
		font-weight: 700;
		line-height: 1.15;
	}
	.title b {
		font-family: var(--display);
		font-weight: 400;
		margin-right: 0.15rem;
		color: var(--butter);
	}
	.first .title {
		font-size: 1.6rem;
	}
	.look { animation: look 9s ease-in-out infinite; }
	@keyframes look {
		0%, 25%, 100% { transform: none; }
		32%, 52% { transform: translateX(-9px); }
		60%, 82% { transform: translateX(9px); }
	}
	.surface { animation: surface 7s ease-in-out infinite; }
	@keyframes surface { 50% { transform: translateY(20px); } }
	.glint { animation: float 3.5s ease-in-out infinite; }
	.ripple {
		transform-box: fill-box;
		transform-origin: center;
		animation: ripple 3.5s ease-out infinite;
	}
	@keyframes ripple {
		from { transform: scale(0.8); opacity: 1; }
		to { transform: scale(1.5, 2); opacity: 0; }
	}
	.beam { animation: flicker 2.4s steps(3) infinite; }
	.past {
		opacity: 0.6;
		animation: past 9s ease-in-out infinite;
	}
	.late { animation-delay: -4.5s; }
	@keyframes past { 50% { opacity: 0.06; } }
	@keyframes flicker { 50% { opacity: 0.86; } }
	@keyframes float { 50% { transform: translateY(-7px); } }
	.spin { animation: spin 50s linear infinite; }
	@keyframes spin { to { transform: rotate(360deg); } }
	.lit { animation: flicker 3s steps(2) infinite; }
	.snow { animation: snow 11s linear infinite; }
	@keyframes snow { to { transform: translateY(280px); } }

	@media (min-width: 900px) {
		ol {
			grid-template-columns: 2.07fr 1fr 1fr;
			gap: 1.75rem;
		}
		.first {
			grid-column: 1;
			grid-row: 1 / 3;
		}
	}
</style>
