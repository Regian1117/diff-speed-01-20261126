import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

setFlagsFromString('--no-incremental-marking --no-concurrent-recompilation --no-turbofan --single-threaded-gc --max-semi-space-size=64');

const { run, solveCasesBuffer } = (await import(new URL('./solve.js', import.meta.url).href)) as {
  run: (input: unknown) => string;
  solveCasesBuffer: (buf: Buffer) => Buffer | null;
};

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const raw = readFileSync(join(INPUT_DIR, 'cases.json'));
const fast = solveCasesBuffer(raw);
if (fast !== null) {
  writeFileSync(join(OUTPUT_DIR, 'answers.json'), fast);
} else {
  const cases = JSON.parse(raw.toString('utf8')) as { id: string; input: unknown }[];
  const answers: string[] = new Array(cases.length);
  for (let i = 0; i < cases.length; i++) answers[i] = run(cases[i]!.input);
  writeFileSync(join(OUTPUT_DIR, 'answers.json'), JSON.stringify(answers));
}
