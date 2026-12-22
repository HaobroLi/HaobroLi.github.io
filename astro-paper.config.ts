import { defineAstroPaperConfig } from "./src/types/config";

export default defineAstroPaperConfig({
  site: {
    url: "https://haobroli.github.io/",
    title: "Haobo Li",
    description:
      "Academic blog and research notes on generative models, flow matching, diffusion theory, and reinforcement learning.",
    author: "Haobo Li",
    profile: "https://github.com/HaobroLi",
    ogImage: "default-og.jpg",
    lang: "en",
    timezone: "Asia/Shanghai",
    dir: "ltr",
  },
  posts: {
    perPage: 10,
    perIndex: 10,
  },
  features: {
    lightAndDarkMode: true,
    dynamicOgImage: false,
    showArchives: true,
    showBackButton: true,
    editPost: {
      enabled: false,
      url: "https://github.com/HaobroLi/HaobroLi.github.io/edit/main/",
    },
    search: "pagefind",
    toc: true,
  },
  socials: [{ name: "github", url: "https://github.com/HaobroLi" }],
  shareLinks: [],
});
