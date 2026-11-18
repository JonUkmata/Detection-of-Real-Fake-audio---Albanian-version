// Node built-ins only. Artificial DOM/manifest/storage: no real audio or author ratings.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const crypto = require('node:crypto');
const path = require('node:path');
const template = fs.readFileSync(path.join(__dirname, '../scripts/real_audio_listening_review.html'), 'utf8');
const payload = {schema_version: 1, recordings: Array.from({length: 51}, (_, i) => ({
  recording_id: 'fixture-' + i, candidate_id: 'group-' + Math.min(i,49),
  original_text: 'Artificial fixture text', audio_path: 'fixtures/' + i + '.mp3'}))};
const serialized = JSON.stringify(payload);
const digest = crypto.createHash('sha256').update(serialized).digest('hex');
const source = template.split('<script>')[1].split('</script>')[0];

async function browser(storage = new Map(), hash = digest) {
  const elements = new Map(), downloads = [], blobs = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {value:'', textContent:'', checked:false, disabled:false,
      listeners:{}, addEventListener(name, callback) { this.listeners[name] = callback; },
      reportValidity() {}, pause() {}, load() {},
      click() { if (this.download) downloads.push({name:this.download, blob:blobs.get(this.href)}); }});
    return elements.get(id);
  }
  element('manifest').textContent = serialized;
  element('hash').textContent = hash;
  const radios = ['matches','differs','uncertain'].map(answer => { const r = element(answer); r.value = answer; return r; });
  const context = vm.createContext({document:{getElementById:element, querySelectorAll:() => radios,
    createElement:() => element('download')},
    crypto:crypto.webcrypto, TextEncoder, Uint8Array, Blob,
    localStorage:{getItem:key => storage.get(key) ?? null, setItem:(key,value) => storage.set(key,value)},
    URL:{createObjectURL:blob => { const key='blob-'+blobs.size; blobs.set(key,blob);return key; },revokeObjectURL() {}},
    setTimeout:callback => callback(), confirm:() => false});
  vm.runInContext(source,context);
  await new Promise(resolve => setTimeout(resolve, 30));
  return {element, context, storage, downloads,
    state:() => JSON.parse(vm.runInContext('JSON.stringify(exportData())', context)),
    choose:answer => element(answer).listeners.change(),
    note:text => { element('note').value=text; element('note').listeners.input(); },
    import:async data => { const input=element('import'); input.files=[{text:async()=>JSON.stringify(data)}]; await input.onchange({target:input}); }};
}

(async () => {
  let b = await browser();
  assert.equal(b.element('progress').textContent,'0/51 reviewed');
  b.element('next').onclick();
  assert.match(b.element('position').textContent,/2 \/ 51/);
  assert.ok(b.state().rows.every(r=>r.review_status==='pending'));
  b.element('prev').onclick(); b.choose('differs');
  assert.equal(b.state().rows[0].review_status,'reviewed');
  b.element('next').onclick(); // Required note blocks leaving this row.
  assert.match(b.element('position').textContent,/1 \/ 51/);
  b.element('export').onclick(); assert.equal(b.downloads.length,0);
  b.note('Artificial difference'); b.element('next').onclick();
  b.element('unreviewed').onclick(); assert.match(b.element('position').textContent,/3 \/ 51/);
  b.element('audio').listeners.error();
  assert.equal(b.state().rows[2].review_status,'pending');
  assert.equal(b.state().rows[2].playback_error,true);
  b.choose('uncertain'); b.note('Artificial uncertainty');
  b.element('prev').onclick(); b.element('prev').onclick(); b.choose('matches');
  assert.equal(b.state().rows[0].answer,'matches');
  const expected=b.state();
  b.element('export').onclick(); b.element('export').onclick();
  assert.equal(b.downloads.length,2); assert.notEqual(b.downloads[0].name,b.downloads[1].name);
  const exported=JSON.parse(await b.downloads[0].blob.text());
  assert.deepEqual(exported,expected);
  b=await browser(b.storage);
  assert.deepEqual(b.state(),expected); // Reload restores corrections and separate recording answers.
  const blank=(await browser()).state();
  await b.import(blank); assert.deepEqual(b.state(),expected); // Cancel confirmation.
  b.context.confirm=()=>true;
  const wrong=structuredClone(blank);wrong.manifest_sha256='wrong';
  await b.import(wrong);assert.deepEqual(b.state(),expected);
  const duplicate=structuredClone(blank);duplicate.rows[1]=duplicate.rows[0];
  await b.import(duplicate);assert.deepEqual(b.state(),expected);
  await b.import(blank);assert.deepEqual(b.state(),blank);
  assert.equal(b.element('progress').textContent,'0/51 reviewed');
  await b.import(exported); assert.deepEqual(b.state(),expected);
  const blocked=await browser(new Map(),'wrong');
  assert.equal(blocked.element('choices').disabled,true);
  console.log('PASS: 51 artificial rows; navigation, note requirement, correction, reload, playback-error separation, unique export, import roundtrip/cancel/mismatch, manifest hash.');
})().catch(error=>{console.error(error);process.exitCode=1;});
