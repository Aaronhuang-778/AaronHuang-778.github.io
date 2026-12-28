(async function () {
  const display = document.getElementById('github-star-total');
  if (!display) return;

  // Several papers can link to different subdirectories of the same repository.
  const repositories = new Set();
  for (const link of document.querySelectorAll('.paper-box a[href]')) {
    if (link.hostname !== 'github.com' || link.textContent.trim().toLowerCase() !== 'code') continue;
    const [, owner, repo] = link.pathname.toLowerCase().split('/');
    if (owner && repo) repositories.add(owner + '/' + repo.replace(/\.git$/, ''));
  }
  if (!repositories.size) return;

  function render(total) {
    display.textContent = total < 1000 ? String(total) : (Math.round(total / 100) / 10).toFixed(1) + 'K';
    display.title = total.toLocaleString('en-US') + ' GitHub stars';
  }

  const repos = [...repositories].sort();
  const signature = repos.join(',');
  const cacheKey = 'publication-github-stars';
  const day = 24 * 60 * 60 * 1000;
  let cached;
  try {
    cached = JSON.parse(localStorage.getItem(cacheKey));
  } catch {
    // Storage may be unavailable in private browsing.
  }
  if (cached && cached.signature === signature && Number.isSafeInteger(cached.total)) {
    render(cached.total);
    if (Date.now() - cached.updated < day) return;
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);
  const counts = new Map();
  try {
    // Limit concurrent requests and deduplicate renamed repositories by GitHub ID.
    for (let i = 0; i < repos.length; i += 3) {
      await Promise.all(repos.slice(i, i + 3).map(async repo => {
        const response = await fetch('https://api.github.com/repos/' + repo, { signal: controller.signal });
        if (!response.ok) throw new Error('GitHub returned ' + response.status);
        const { id, stargazers_count: stars } = await response.json();
        if (!Number.isSafeInteger(id) || !Number.isSafeInteger(stars) || stars < 0) {
          throw new Error('Invalid repository data');
        }
        counts.set(id, stars);
      }));
    }
    const total = [...counts.values()].reduce((sum, stars) => sum + stars, 0);
    render(total);
    localStorage.setItem(cacheKey, JSON.stringify({ signature, total, updated: Date.now() }));
  } catch {
    // Keep the last complete count (or the HTML snapshot) on failure.
    controller.abort();
  } finally {
    clearTimeout(timeout);
  }
})();
