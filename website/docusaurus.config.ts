import { themes as prismThemes } from 'prism-react-renderer';
import type { Config } from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';
import { readFileSync } from 'node:fs';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

const releasedVersions = JSON.parse(
  readFileSync(new URL('./versions.json', import.meta.url), 'utf-8'),
) as string[];

const latestVersion = releasedVersions[0] ?? 'current';
const docsVersions = Object.fromEntries([
  [
    'current',
    {
      label: 'latest (development)',
      path: 'master',
    },
  ],
  ...releasedVersions.map((version, index) => [
    version,
    {
      label: index === 0 ? `${version} (latest release)` : version,
      path: index === 0 ? '' : version,
    },
  ]),
]);

const repoTreeUrl = 'https://github.com/apache/mahout/tree/main';

// Docusaurus builds the "Edit this page" link from the directory it reads
// (website/docs, website/blog), but those are copies made by
// scripts/sync-docs.js. Point the links at the files contributors should
// actually edit: /docs for current docs and blog posts, and
// website/versioned_docs for released snapshots.
const docsEditUrl = ({
  version,
  versionDocsDirPath,
  docPath,
}: {
  version: string;
  versionDocsDirPath: string;
  docPath: string;
}): string =>
  version === 'current'
    ? `${repoTreeUrl}/docs/${docPath}`
    : `${repoTreeUrl}/website/${versionDocsDirPath}/${docPath}`;

const blogEditUrl = ({ blogPath }: { blogPath: string }): string =>
  `${repoTreeUrl}/docs/blog/${blogPath}`;

const config: Config = {
  title: 'Apache Mahout',
  tagline: 'Distributed Linear Algebra & Quantum Computing',
  favicon: 'img/mahout-favicon.png',

  future: {
    v4: true,
  },

  url: 'https://mahout.apache.org',
  baseUrl: '/',

  organizationName: 'apache',
  projectName: 'mahout',

  onBrokenLinks: 'warn',

  i18n: {
    defaultLocale: 'en',
    locales: ['en'],
  },

  markdown: {
    format: 'detect',
    hooks: {
      onBrokenMarkdownLinks: 'warn',
    },
    remarkRehypeOptions: {
      // Allow HTML pass-through for math
    },
  },

  presets: [
    [
      'classic',
      {
        docs: {
          path: './docs/',
          sidebarPath: './sidebars.ts',
          editUrl: docsEditUrl,
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
          lastVersion: latestVersion,
          versions: docsVersions,
        },
        blog: {
          showReadingTime: true,
          feedOptions: {
            type: ['rss', 'atom'],
            xslt: true,
          },
          editUrl: blogEditUrl,
          blogTitle: 'News & Updates',
          blogDescription: 'Apache Mahout project news, releases, and community updates',
          postsPerPage: 'ALL',
          blogSidebarCount: 'ALL',
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
          onUntruncatedBlogPosts: 'ignore',
          onInlineTags: 'ignore',
        },
        theme: {
          customCss: './src/css/custom.css',
        },
      } satisfies Preset.Options,
    ],
  ],

  plugins: [
    [
      '@docusaurus/plugin-client-redirects',
      {
        // Only include redirects for paths that are known to exist
        // Additional redirects can be added after build verification
        createRedirects(existingPath: string) {
          // Redirect /news.html to /blog
          if (existingPath === '/blog') {
            return ['/news.html', '/news'];
          }
          // Keep /docs/qumat/getting-started as the canonical getting-started URL.
          if (existingPath === '/docs/qumat/getting-started') {
            return [
              '/docs/download',
              '/docs/download/quickstart',
            ];
          }
          if (existingPath === '/docs/master/qumat/getting-started') {
            return ['/docs/next/download', '/docs/next/download/quickstart'];
          }
          return undefined;
        },
      },
    ],
  ],

  themeConfig: {
    image: 'img/mascot_with_text.png',
    colorMode: {
      defaultMode: 'light',
      respectPrefersColorScheme: true,
    },
    navbar: {
      title: 'Apache Mahout',
      logo: {
        alt: 'Apache Mahout Logo',
        src: 'img/mahout-icon-white.svg',
      },
      items: [
        // About dropdown
        {
          type: 'dropdown',
          label: 'About',
          position: 'left',
          items: [
            {
              label: 'Apache Software Foundation',
              href: 'https://www.apache.org/',
            },
            {
              label: 'How the ASF Works',
              href: 'https://www.apache.org/foundation/how-it-works.html',
            },
            {
              label: 'License',
              href: 'https://www.apache.org/licenses/',
            },
            {
              label: 'Events',
              href: 'https://www.apache.org/events/current-event',
            },
            {
              label: 'Security',
              href: 'https://www.apache.org/security/',
            },
            {
              label: 'Sponsorship',
              href: 'https://www.apache.org/foundation/sponsorship.html',
            },
            {
              label: 'Thanks',
              href: 'https://www.apache.org/foundation/thanks.html',
            },
            {
              label: 'Privacy',
              href: 'https://privacy.apache.org/policies/privacy-policy-public.html',
            },
          ],
        },
        // Docs dropdown (mirrors the top level of the docs sidebar)
        {
          type: 'dropdown',
          label: 'Docs',
          position: 'left',
          items: [
            {
              type: 'doc',
              docId: 'index',
              label: 'Overview',
            },
            {
              type: 'doc',
              docId: 'qumat/getting-started',
              label: 'Getting Started',
            },
            {
              type: 'doc',
              docId: 'qumat/index',
              label: 'Qumat (Circuits)',
            },
            {
              type: 'doc',
              docId: 'qdp/index',
              label: 'QDP (Data Encoding)',
            },
          ],
        },
        // Download
        {
          type: 'doc',
          docId: 'qumat/getting-started',
          label: 'Download',
          position: 'left',
        },
        // Powered By
        {
          to: '/powered-by',
          label: 'Powered By',
          position: 'left',
        },
        // Resources dropdown
        {
          type: 'dropdown',
          label: 'Resources',
          position: 'left',
          items: [
            {
              type: 'doc',
              docId: 'advanced/index',
              label: 'PQC Guides',
            },
            {
              type: 'doc',
              docId: 'learning/quantum-computing-primer/index',
              label: 'Quantum Computing Primer',
            },
            {
              type: 'doc',
              docId: 'learning/papers/index',
              label: 'Research Papers',
            },
            {
              type: 'doc',
              docId: 'learning/books-tutorials-and-talks',
              label: 'Books, Tutorials & Talks',
            },
            {
              type: 'doc',
              docId: 'learning/professional-support',
              label: 'Professional Support',
            },
          ],
        },
        // Community dropdown
        {
          type: 'dropdown',
          label: 'Community',
          position: 'left',
          items: [
            {
              type: 'doc',
              docId: 'community/index',
              label: 'Overview',
            },
            {
              type: 'doc',
              docId: 'community/who-we-are',
              label: 'Who We Are',
            },
            {
              type: 'doc',
              docId: 'community/mailing-lists',
              label: 'Mailing Lists',
            },
            {
              label: 'Issue Tracker',
              href: 'https://issues.apache.org/jira/browse/MAHOUT',
            },
            {
              type: 'doc',
              docId: 'about/how-to-contribute',
              label: 'How to Contribute',
            },
            {
              type: 'doc',
              docId: 'community/code-of-conduct',
              label: 'Code of Conduct',
            },
            {
              type: 'doc',
              docId: 'community/pr-policy-and-review-guidelines',
              label: 'PR Policy & Review',
            },
          ],
        },
        // News (Blog)
        {
          type: 'dropdown',
          label: 'News',
          position: 'left',
          items: [
            {
              label: 'Blog',
              to: '/blog',
            },
            {
              label: 'Meeting Minutes',
              to: '/blog/minutes',
            },
          ],
        },
        // Version dropdown
        {
          type: 'docsVersionDropdown',
          position: 'right',
        },
        // GitHub
        {
          href: 'https://github.com/apache/mahout',
          position: 'right',
          className: 'header-github-link',
          'aria-label': 'GitHub repository',
        },
      ],
    },
    footer: {
      style: 'dark',
      links: [
        {
          title: 'Documentation',
          items: [
            {
              label: 'Qumat Overview',
              to: '/docs/qumat',
            },
            {
              label: 'Getting Started',
              to: '/docs/qumat/getting-started',
            },
            {
              label: 'API Reference',
              to: '/docs/qumat/api',
            },
          ],
        },
        {
          title: 'Community',
          items: [
            {
              label: 'Mailing Lists',
              to: '/docs/community/mailing-lists',
            },
            {
              label: 'Issue Tracker',
              href: 'https://issues.apache.org/jira/browse/MAHOUT',
            },
            {
              label: 'Who We Are',
              to: '/docs/community/who-we-are',
            },
            {
              label: 'Powered By',
              to: '/powered-by',
            },
          ],
        },
        {
          title: 'More',
          items: [
            {
              label: 'News',
              to: '/blog',
            },
            {
              label: 'GitHub',
              href: 'https://github.com/apache/mahout',
            },
            {
              label: 'Apache Software Foundation',
              href: 'https://www.apache.org/',
            },
            {
              label: 'Security',
              href: 'https://www.apache.org/security/',
            },
            {
              label: 'Privacy',
              href: 'https://privacy.apache.org/policies/privacy-policy-public.html',
            },
          ],
        },
      ],
      copyright: `Copyright © ${new Date().getFullYear()} The Apache Software Foundation. Apache Mahout, Mahout, Apache, the Apache feather logo, and the Apache Mahout project logo are either registered trademarks or trademarks of The Apache Software Foundation in the United States and other countries.`,
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
      additionalLanguages: ['python', 'java', 'scala', 'rust', 'bash'],
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
