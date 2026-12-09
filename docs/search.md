---
title: Search
search:
  exclude: true
hide:
  - toc
  - navigation
---

<h1 class="pn-search-heading">Search</h1>

<div id="pn-search-root">
  <div class="pn-search-bar-wrap">
    <div class="pn-search-bar">
      <svg class="pn-search-bar__icon" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M9.5 3A6.5 6.5 0 0 1 16 9.5c0 1.61-.59 3.09-1.56 4.23l.27.27h.79l5 5-1.5 1.5-5-5v-.79l-.27-.27A6.516 6.516 0 0 1 9.5 16 6.5 6.5 0 0 1 3 9.5 6.5 6.5 0 0 1 9.5 3m0 2C7 5 5 7 5 9.5S7 14 9.5 14 14 12 14 9.5 12 5 9.5 5Z"/></svg>
      <input id="pn-search-input" type="search" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="Search titles, methods, or keywords (e.g. diffusion, reasoning, 3DGS)…" aria-label="Search paper notes">
      <button type="button" id="pn-search-clear-input" class="pn-search-clear-input" aria-label="Clear query" hidden>&times;</button>
      <kbd class="pn-search-bar__kbd" aria-hidden="true">/</kbd>
    </div>
    <button type="button" id="pn-filter-toggle" class="pn-filter-toggle" aria-expanded="false" aria-controls="pn-search-sidebar">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M6 13h12v-2H6m-3-5v2h18V6M10 18h4v-2h-4v2Z"/></svg>
      <span>Filters</span>
      <span id="pn-filter-toggle-badge" class="pn-filter-toggle__badge" hidden></span>
    </button>
  </div>

  <div id="pn-active-filters" class="pn-active-filters" hidden></div>

  <div class="pn-search-layout">
    <aside id="pn-search-sidebar" class="pn-search-sidebar" aria-label="Search filters">
      <div id="pn-search-box" class="pn-search-refine">
        <div class="pn-search-venues">
          <div class="pn-search-venue-heading">
            <span>Conferences</span>
            <div class="pn-filter-actions">
              <button type="button" id="pn-venues-select-all" class="pn-filter-action">Select all</button>
              <button type="button" id="pn-venues-clear-all" class="pn-filter-action">Clear all</button>
            </div>
          </div>
          <fieldset id="pn-search-conference-filter" aria-label="Filter by conference" disabled>
            <legend>Conference</legend>
            <div id="pn-search-conferences"></div>
          </fieldset>
        </div>
        <fieldset id="pn-search-area" disabled>
          <div class="pn-area-heading">
            <legend>Research fields</legend>
            <div class="pn-filter-actions">
              <button type="button" class="pn-filter-action pn-area-select-all">Select all</button>
              <button type="button" class="pn-filter-action pn-area-clear">Clear all</button>
              <button type="button" class="pn-filter-action pn-area-toggle-all">Expand all</button>
            </div>
          </div>
          <input type="search" id="pn-area-filter-input" class="pn-area-filter-input" placeholder="Filter subfields…" aria-label="Filter research fields" autocomplete="off" spellcheck="false">
          <div class="pn-area-help">Check a group to select all subfields; counts reflect selected conferences.</div>
          <div class="pn-area-groups"></div>
        </fieldset>
      </div>
    </aside>

    <section class="pn-search-main" aria-label="Search results">
      <div class="pn-results-toolbar">
        <div id="pn-search-status" role="status" aria-live="polite"></div>
        <div id="pn-sort-wrap" class="pn-sort-wrap" hidden>
          <label for="pn-sort-select" class="pn-sort-label">Sort</label>
          <select id="pn-sort-select" class="pn-sort-select" aria-label="Sort results">
            <option value="relevance">Relevance</option>
            <option value="newest">Newest conference</option>
          </select>
        </div>
      </div>
      <div id="pn-search-empty-guide" class="pn-empty-guide" hidden></div>
      <ol id="pn-search-results"></ol>
    </section>
  </div>
</div>
