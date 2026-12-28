const fs = require('node:fs');
fs.copyFileSync(require.resolve('vue/dist/vue.esm-browser.prod.js'), 'static/vue.runtime.js');

