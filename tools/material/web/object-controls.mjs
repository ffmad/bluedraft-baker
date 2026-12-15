// Markup contains only static labels. Keep file and material names out of HTML.
export function setupObjectControls(by) {
  by('open').insertAdjacentHTML(
    'beforebegin',
    '<button id="model-open" title="Open a GLB or return to the loaded model">Model</button><input type="file" id="model-input" accept=".glb,.bdmaterial,model/gltf-binary" hidden>',
  );
  by('undo').insertAdjacentHTML(
    'beforebegin',
    `
    <div id="model-looks" role="group" aria-label="Choose the look to edit" hidden>
      <button id="look-a" aria-pressed="false" aria-label="Edit look A">A</button>
      <button id="look-b" aria-pressed="false" aria-label="Edit look B">B</button>
    </div>`,
  );
  by('compare').insertAdjacentHTML(
    'afterend',
    `
    <button id="model-compare" aria-pressed="false" title="Drag to compare the original and edited model" aria-label="Compare model finishes"><svg aria-hidden="true"><use href="#compareicon"/></svg><span>Compare</span></button>`,
  );
  by('canvasbox').insertAdjacentHTML(
    'beforeend',
    `
 <div id="stage3d">
  <div id="model-curtain" hidden>
   <div id="model-grip" role="slider" tabindex="0" aria-label="Comparison divider" aria-valuemin="5" aria-valuemax="95" aria-valuenow="50">
     <span id="model-left">Original</span><span id="model-right">Edited</span>
     <svg width="33" height="33" viewBox="0 0 34 34" aria-hidden="true"><circle cx="17" cy="17" r="15" stroke-width="1.5" fill="#152321" stroke="#f2fff9"/><path d="M13.5 13 9 17l4.5 4M20.5 13l4.5 4-4.5 4" stroke="#acf8e3" stroke-width="1.9" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
   </div>
  </div>
 </div>
 <div id="model-top" class="model-tools">
  <button id="show-tile" title="Return to the material swatch" aria-label="Return to swatch">‹ <span>Swatch</span></button>
  <select id="model-slots" aria-label="Model material"></select>
  <button id="model-focus" title="Frame selected material" aria-label="Focus">Focus</button>
  <button id="model-fit" title="Frame whole model">Fit</button>
 </div>
 <div id="model-review" class="model-tools">
  <button id="model-source" aria-pressed="false">Original</button>
  <button id="model-settings" title="Edit physical mapping and normal scale" aria-label="Fit settings"><span>Fit settings</span></button>
 </div>
 <div id="model-notice" role="status" hidden></div>
 <div id="model-bottom" class="model-tools">
  <span id="model-backend"></span>
  <select id="model-clips" aria-label="Animation"></select>
  <button id="model-play" aria-label="Play animation">▶</button>
  <input type="range" id="model-time" min="0" max="1000" value="0" aria-label="Animation time">
  <output id="model-seconds">0.00 s</output>
  <button id="model-solo" disabled aria-pressed="false" title="Inspect only this finish">Solo</button>
 </div>`,
  );
  by('quality').insertAdjacentHTML(
    'beforebegin',
    `
 <button id="model-keep" title="Keep this finish when previewing another material">Keep</button>
 <button id="model-export" title="Save a study, bake GLB or manage finishes" aria-label="Save model">Save…</button>
 <button id="model-swap" title="Load another model">Open</button>`,
  );
  document.body.insertAdjacentHTML(
    'beforeend',
    `
 <dialog id="model-picker" class="object-dialog" aria-labelledby="picker-title">
  <div class="row"><h2 id="picker-title">Preview on your model</h2><button data-dismiss>Close</button></div>
  <p>Choose a study (.bdmaterial) or an uncompressed, self-contained GLB up to 32 MiB. Files stay on your device.</p>
  <p id="model-warning" hidden></p>
  <button id="model-choose" class="primary">Open model or study</button>
  <output id="model-error" role="alert"></output>
 </dialog>
 <dialog id="model-fit-panel" class="object-dialog" aria-labelledby="fit-title">
  <div class="row"><h2 id="fit-title">Fit the surface</h2><button data-dismiss>Close</button></div>
  <p id="fit-name"></p><p id="model-scale"></p>
  <label>Texture coordinates<select id="model-uv"><option value="auto">Measured UVs</option><option value="panels">New panels</option><option value="wrap">Wrap curved surface</option></select></label>
  <p id="uv-hint"></p>
  <label>Keep original colour<input type="checkbox" id="model-detail"></label>
  <p>Keep printed artwork and alpha with this setting. Both modes replace roughness, metallic and normal maps.</p>
  <label>Normal strength<input type="number" min="0" max="8" step="0.05" value="0.7" id="model-strength"></label>
  <output id="fit-error" role="alert"></output>
  <div class="row"><button id="clear-preview">Clear preview</button><button class="primary" id="apply-fit">Preview changes</button></div>
 </dialog>
 <dialog id="model-save" class="object-dialog" aria-labelledby="save-title">
  <div class="row"><h2 id="save-title">Save model</h2><button data-dismiss>Close</button></div>
  <div class="save-grid"><section class="finish-stack"><p id="model-name"></p>
  <div id="model-bindings"></div></section><section class="finish-options">
  <div class="study-card">
  <div class="row"><button id="save-study">Save study</button><button id="save-plan">Setup only</button></div>
  <p id="pair-hint" hidden></p>
  <p>A study includes the complete original GLB, your finishes and the current view. Check for private model data before sharing.</p>
  </div>
  <div class="row"><button id="study-source">Original GLB</button><button id="open-plan">Load setup</button></div>
  <div class="row"><button id="copy-look">Duplicate as B</button><button id="load-look">Load B setup</button><button id="close-look" hidden>Remove other look</button></div>
  <input type="file" id="look-file" accept="application/json,.json" hidden>
  <input type="file" id="plan-file" accept="application/json,.json" hidden>
  <label>Resolution per tile<select id="model-res"><option>128</option><option>256</option><option selected>512</option><option>1024</option></select></label>
  <label>Samples per pixel<select id="model-samples"><option>1</option><option>4</option><option>16</option></select></label>
  </section></div>
  <output id="model-progress" role="status"></output>
  <div class="row model-actions">
    <button id="cancel-model">Cancel</button>
    <button class="primary" id="bake-model">Bake GLB</button>
    <a id="get-model" class="primary" hidden download>Download GLB</a>
    <button id="get-receipt" hidden>Report</button>
  </div>
 </dialog>
 `,
  );
  for (const button of document.querySelectorAll('dialog.object-dialog [data-dismiss]'))
    button.onclick = () => button.closest('dialog').close();
}
