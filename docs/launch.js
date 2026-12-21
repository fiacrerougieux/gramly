{
 const button = document.getElementById('copy-command');
 const command = document.getElementById('launch-command');
 if (navigator.clipboard && navigator.clipboard.writeText) {
  button.hidden = false;
  button.addEventListener('click', async () => {
   try {
    await navigator.clipboard.writeText(command.textContent);
    button.textContent = 'Copied';
   } catch {
    const range = document.createRange();
    range.selectNodeContents(command);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    button.textContent = 'Selected';
   }
   setTimeout(() => { button.textContent = 'Copy'; }, 2400);
  });
 }
}
