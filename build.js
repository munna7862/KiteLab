const fs=require('fs');
const model=fs.readFileSync('model.js','utf8');
const page=fs.readFileSync('index.html','utf8').replace('<script src="model.js"></script>',()=>'<script>'+model+'</script>');
fs.writeFileSync('../KiteLab.html',page);
