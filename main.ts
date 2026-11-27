import { setFlagsFromString } from 'node:v8';

setFlagsFromString('--no-incremental-marking --no-concurrent-recompilation --no-turbofan --single-threaded-gc --no-wasm-tier-up --max-semi-space-size=64');

const { solveCasesFile } = (await import(new URL('./solve.js', import.meta.url).href)) as {
  solveCasesFile: (inPath: string, outPath: string) => boolean;
};

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

solveCasesFile(`${INPUT_DIR}/cases.json`, `${OUTPUT_DIR}/answers.json`);
