const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const { before, test } = require('node:test');
const oniguruma = require('vscode-oniguruma');
const textmate = require('vscode-textmate');
const { contributes } = require('../package.json');

const extensionRoot = path.resolve(__dirname, '..');
let grammar;

before(async () => {
  await oniguruma.loadWASM(readFileSync(require.resolve('vscode-oniguruma/release/onig.wasm')));
  const language = contributes.languages.find(({ extensions }) => extensions.includes('.sis'));
  assert.equal(language.id, 'sisal');
  assert.ok(language.extensions.includes('.sisal'));
  const contribution = contributes.grammars.find((entry) => entry.language === language.id);
  const filename = path.join(extensionRoot, contribution.path);
  const raw = textmate.parseRawGrammar(readFileSync(filename, 'utf8'), filename);
  assert.equal(raw.scopeName, contribution.scopeName);
  const registry = new textmate.Registry({
    onigLib: Promise.resolve(oniguruma),
    loadGrammar: async (scope) => scope === raw.scopeName ? raw : null,
  });
  grammar = await registry.loadGrammar(contribution.scopeName);
});

function tokenize(source) {
  let state = textmate.INITIAL;
  return source.split(/\r?\n/).flatMap((line) => {
    const { tokens, ruleStack } = grammar.tokenizeLine(line, state);
    state = ruleStack;
    return tokens.map(({ startIndex, endIndex, scopes }) => ({
      text: line.slice(startIndex, endIndex),
      scopes,
    }));
  });
}

function scoped(tokens, scope) {
  return tokens.filter((token) => token.scopes.includes(scope)).map((token) => token.text);
}

test('highlights declarations, indexing arithmetic and reductions in the compiler example', () => {
  const tokens = tokenize(readFileSync(path.join(extensionRoot, '../../examples/dot_product.sis'), 'utf8'));
  assert.deepEqual(scoped(tokens, 'entity.name.function.sisal'), ['dot_product']);
  assert.deepEqual(scoped(tokens, 'entity.name.type.sisal'), ['Vector']);
  assert.deepEqual(scoped(tokens, 'storage.type.sisal'), ['type', 'array', 'real', 'integer', 'real']);
  assert.deepEqual(scoped(tokens, 'keyword.operator.word.sisal'), ['sum']);
  assert.deepEqual(scoped(tokens, 'keyword.operator.sisal'), ['=', ':=', '*']);
  assert.deepEqual(scoped(tokens, 'constant.numeric.sisal'), ['1']);
});

test('declarations can span comments and lines, including after end function', () => {
  const tokens = tokenize('FuNcTiOn % Function fake\n  My_Func(returns real) 1. END % closing\n FuNctIon\nTyPe\n Alias = array [integer]');
  assert.deepEqual(scoped(tokens, 'entity.name.function.sisal'), ['My_Func']);
  assert.deepEqual(scoped(tokens, 'entity.name.type.sisal'), ['Alias']);
  assert.deepEqual(scoped(tokens, 'keyword.control.sisal'), ['returns', 'END', 'FuNctIon']);
});

test('numeric and keyword boundaries preserve identifiers and complete exponents', () => {
  const tokens = tokenize('sum_1 before integer2 dot_product(x) 0 1. 2.5 . 3E-2 4.D+3 -5 * TRUE ~= Nil');
  assert.deepEqual(scoped(tokens, 'constant.numeric.sisal'), ['0', '1.', '2.5', '3E-2', '4.D+3', '5']);
  assert.deepEqual(scoped(tokens, 'constant.language.sisal'), ['TRUE', 'Nil']);
  assert.deepEqual(scoped(tokens, 'entity.name.function.call.sisal'), ['dot_product']);
  assert.deepEqual(scoped(tokens, 'keyword.operator.sisal'), ['-', '*', '~=']);
  assert.deepEqual(scoped(tokens, 'keyword.control.sisal'), []);
  assert.deepEqual(scoped(tokens, 'keyword.operator.word.sisal'), []);
  assert.deepEqual(scoped(tokens, 'storage.type.sisal'), []);
});

test('quotes protect percent signs and escapes, comments protect their contents', () => {
  const tokens = tokenize(String.raw`"for % \" end" '%' '\007' % "sum" 12`);
  assert.deepEqual(scoped(tokens, 'constant.character.escape.sisal'), ['\\"', '\\007']);
  assert.equal(scoped(tokens, 'comment.line.percentage.sisal').join(''), '% "sum" 12');
  assert.equal(scoped(tokens, 'string.quoted.single.sisal').join(''), "'%''\\007'");
  assert.deepEqual(scoped(tokens, 'keyword.control.sisal'), []);
  assert.deepEqual(scoped(tokens, 'constant.numeric.sisal'), []);
});

test('an unfinished literal ends at the line boundary', () => {
  const tokens = tokenize('"unfinished\nFOR i in 1, 2');
  assert.deepEqual(scoped(tokens, 'keyword.control.sisal'), ['FOR', 'in']);
  assert.deepEqual(scoped(tokens, 'constant.numeric.sisal'), ['1', '2']);
});
