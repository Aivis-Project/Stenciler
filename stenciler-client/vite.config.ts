import { vitePlugin as remix } from '@remix-run/dev';
import esbuild from 'esbuild';
import { defineConfig, type Plugin } from 'vite';
import babel from 'vite-plugin-babel';
import tsconfigPaths from 'vite-tsconfig-paths';


const AUDIO_WORKLET_QUERY = '?audio-worklet';


/**
 * AudioWorklet は import 付きのスクリプトを読めない。
 * SoundTouch 処理器を1ファイルへ束ね、blob URL として渡す。
 */
function audioWorkletPlugin(): Plugin {
    return {
        name: 'audio-worklet',
        enforce: 'pre',
        async resolveId(source, importer) {
            if (source.endsWith(AUDIO_WORKLET_QUERY) === false) {
                return null;
            }
            const specifier = source.slice(0, -AUDIO_WORKLET_QUERY.length);
            const resolved = await this.resolve(specifier, importer, { skipSelf: true });
            if (resolved === null) {
                return null;
            }
            return `\0${resolved.id}${AUDIO_WORKLET_QUERY}`;
        },
        async load(id) {
            if (id.startsWith('\0') === false || id.endsWith(AUDIO_WORKLET_QUERY) === false) {
                return null;
            }
            const entry = id.slice(1, -AUDIO_WORKLET_QUERY.length);
            const result = await esbuild.build({
                entryPoints: [entry],
                bundle: true,
                format: 'esm',
                write: false,
                platform: 'browser',
                target: 'es2022',
                legalComments: 'none',
            });
            const code = result.outputFiles[0].text;
            return `export default URL.createObjectURL(new Blob([${JSON.stringify(code)}], { type: 'application/javascript' }));`;
        },
    };
}


export default defineConfig({
    build: {
        // DAW エディタ本体は依存が大きいため、AIVM-Generator と同じく警告閾値を緩和する
        chunkSizeWarningLimit: 3 * 1024,
    },
    server: {
        host: '0.0.0.0',
        port: 10400,
        strictPort: true,
        // 開発サーバーでは API リクエストをバックエンド (port 10401) にプロキシする
        // これにより yarn build せずにフロントエンドの変更を即座に反映できる
        proxy: {
            '/api': {
                target: 'http://localhost:10401',
                changeOrigin: true,
            },
        },
    },
    worker: {
        // FLAC エンコード用の Worker はモジュール Worker として読み込み、依存を本体と同じ ES モジュールで束ねる
        format: 'es',
    },
    preview: {
        host: '0.0.0.0',
        port: 10400,
        strictPort: true,
    },
    plugins: [
        audioWorkletPlugin(),
        remix({
            ssr: false,
            buildDirectory: 'dist',
            ignoredRouteFiles: ['**/.*', '**/*.scss', '**/*.css'],
        }),
        tsconfigPaths(),

        // @preact/signals-react の Babel transform を有効化
        // TypeScript と JSX をパースするために preset-typescript と preset-react が必要
        // SSR ファイル (entry.server.tsx) は除外して、クライアントサイドのみ変換する
        // vite-plugin-babel 1.7.0 以降は include の既定値が JS/JSX に絞られるため、TSX も明示的に含める
        babel({
            include: /\.[jt]sx?$/,
            babelConfig: {
                presets: [
                    ['@babel/preset-typescript', { isTSX: true, allExtensions: true }],
                    ['@babel/preset-react', { runtime: 'automatic' }],
                ],
                plugins: [['module:@preact/signals-react-transform', { mode: 'manual' }]],
            },
            exclude: [/entry\.server\.tsx$/, /node_modules/],
        }),
    ],
    css: {
        modules: {
            localsConvention: 'camelCase',
        },
    },
});
