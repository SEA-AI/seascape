# Changelog

## [0.3.0](https://github.com/SEA-AI/seascape/compare/v0.2.0...v0.3.0) (2026-12-26)


### Features

* **agc:** slide the EVIDIR's contrast at its measured speed ([#646](https://github.com/SEA-AI/seascape/issues/646)) ([7a638f5](https://github.com/SEA-AI/seascape/commit/7a638f56b7a3c57175bc85642baa91753d6e7e19))
* **agc:** tone Watchkeeper frames like its Boson+, and cap FLIR's gain in FLIR's unit ([#634](https://github.com/SEA-AI/seascape/issues/634)) ([2c7f5ae](https://github.com/SEA-AI/seascape/commit/2c7f5ae7a0242b8881e3c8feb7c34cea11064ccc))
* **labels:** give every target an id and its whole box at each instant ([#620](https://github.com/SEA-AI/seascape/issues/620)) ([3c72270](https://github.com/SEA-AI/seascape/commit/3c722708dd271dbd9c83bb9e77236f1c09645ffd))
* **land:** grow branched trees over cracked rock ([#623](https://github.com/SEA-AI/seascape/issues/623)) ([42e93d0](https://github.com/SEA-AI/seascape/commit/42e93d01b0cbd5d616cbb9f07b925deea4049e39))
* **land:** put islands and coasts on the sea ([#621](https://github.com/SEA-AI/seascape/issues/621)) ([fb10a48](https://github.com/SEA-AI/seascape/commit/fb10a48641a3615364a41071c11eea2954f058b1))
* **land:** put villages, ledges and cold shade on the shore ([#631](https://github.com/SEA-AI/seascape/issues/631)) ([db351f9](https://github.com/SEA-AI/seascape/commit/db351f98c75ac10b360313293156b313da6424d6))
* **land:** vary heat by tree, sun shade and ground patch, and give soil its own zone ([#624](https://github.com/SEA-AI/seascape/issues/624)) ([19618ad](https://github.com/SEA-AI/seascape/commit/19618ad943fef6d1d6b6c56ef56328fda746157c))
* lay a rig's bands over each other in one panorama ([#597](https://github.com/SEA-AI/seascape/issues/597)) ([e6a1288](https://github.com/SEA-AI/seascape/commit/e6a1288af5424a8f50995688a772c1ac242d9bb4))
* **microbolometer:** carry LWIR noise over frames and hold a fixed pattern ([#639](https://github.com/SEA-AI/seascape/issues/639)) ([2e2fdfb](https://github.com/SEA-AI/seascape/commit/2e2fdfbe37a0cb38bcc9a2b2582df54c80ad18e8))
* **microbolometer:** lag the LWIR picture behind a turning camera ([#640](https://github.com/SEA-AI/seascape/issues/640)) ([4587b3e](https://github.com/SEA-AI/seascape/commit/4587b3e3171d0f2d268f50ecde612707025eb822))
* **microbolometer:** lean a turning LWIR picture as its rows are read in turn ([#641](https://github.com/SEA-AI/seascape/issues/641)) ([e041f57](https://github.com/SEA-AI/seascape/commit/e041f5734a96f38831b168830e5a5f6fbb98bcc8))
* **microbolometer:** split the EVIDIR's smear into a 10 ms lag and its filter ([#643](https://github.com/SEA-AI/seascape/issues/643)) ([9e706ca](https://github.com/SEA-AI/seascape/commit/9e706ca8a30171f2015f2e6275e192ebc1153224))
* **presets:** give the EVIDIR its fixed pattern ([#645](https://github.com/SEA-AI/seascape/issues/645)) ([660855a](https://github.com/SEA-AI/seascape/commit/660855a395d4d4a4f43b3857855196bd32662aa3))
* **recording:** carry labels.json in each recording folder ([#616](https://github.com/SEA-AI/seascape/issues/616)) ([3ac4475](https://github.com/SEA-AI/seascape/commit/3ac44753aa71a023d2b64a32fc2260843c28e8f8))
* **rigview:** draw the rig view in SEA.AI's brand ([#612](https://github.com/SEA-AI/seascape/issues/612)) ([27b3b1f](https://github.com/SEA-AI/seascape/commit/27b3b1f6608f34392d2a02edaa8a9d5301044b3a))
* **SEA-855:** previs a scenario from above and from behind, with --video ([#608](https://github.com/SEA-AI/seascape/issues/608)) ([68ca05b](https://github.com/SEA-AI/seascape/commit/68ca05b8a7ae1b97ff1ca35d890cffcc523fe533))
* **SEA-855:** publish a recording to W&B with recording --publish ([#609](https://github.com/SEA-AI/seascape/issues/609)) ([707f7fc](https://github.com/SEA-AI/seascape/commit/707f7fc141b3e00bd13472e30998bdef87b68127))
* **SEA-855:** publish renders to W&B with a publish-dataset skill, sync first ([#508](https://github.com/SEA-AI/seascape/issues/508)) ([db7310c](https://github.com/SEA-AI/seascape/commit/db7310c77d69be8a81d736bc1834fefe1874a028))
* **SEA-855:** render progress in W&B's Logs tab, and no previs stills in a published run ([#611](https://github.com/SEA-AI/seascape/issues/611)) ([6e91a24](https://github.com/SEA-AI/seascape/commit/6e91a24e33d993fc10cca2046e833040d07e3890))
* **SEA-855:** replace seascape sync with render --parallel and recording &lt;toml&gt; ([#607](https://github.com/SEA-AI/seascape/issues/607)) ([fe42a0e](https://github.com/SEA-AI/seascape/commit/fe42a0ed58b73b64c05bacaa3ded7be2f23c377b))
* **sea:** draw waves down to half a metre as geometry ([#626](https://github.com/SEA-AI/seascape/issues/626)) ([a8ae456](https://github.com/SEA-AI/seascape/commit/a8ae456c1c0ba418549745156fe40a747d90845f))
* **sky:** add rural haze for air off the land ([#627](https://github.com/SEA-AI/seascape/issues/627)) ([4b2a19c](https://github.com/SEA-AI/seascape/commit/4b2a19c5cefac837d1c766b8a1cf2f6d49ae5c53))
* write each render's scenario beside its labels; run any command in the image ([#602](https://github.com/SEA-AI/seascape/issues/602)) ([1f12915](https://github.com/SEA-AI/seascape/commit/1f129151bbf238cf5995d626e224e230bc33f97b))


### Bug Fixes

* **agc:** give a smooth sky few greys in the information-based mode ([#625](https://github.com/SEA-AI/seascape/issues/625)) ([6a17905](https://github.com/SEA-AI/seascape/commit/6a1790541735cc21150f8051dd2f385f35a1897f))
* **land:** warm leaves in the open past their stand's mean in LWIR ([#633](https://github.com/SEA-AI/seascape/issues/633)) ([b1670e9](https://github.com/SEA-AI/seascape/commit/b1670e94a74fd1ce7a41ad445dfc840fa40f7c82))
* **presets:** leave the EVIDIR's frame filter off ([#644](https://github.com/SEA-AI/seascape/issues/644)) ([6098c07](https://github.com/SEA-AI/seascape/commit/6098c07beef9090ced9a349a64e190e28a44ef41))


### Performance Improvements

* **land:** plant only what a render's cameras see ([#649](https://github.com/SEA-AI/seascape/issues/649)) ([4ba093a](https://github.com/SEA-AI/seascape/commit/4ba093a8c041a641228564cd8261aa1afb52ca28))
* **land:** test all plants against the hills at once ([#650](https://github.com/SEA-AI/seascape/issues/650)) ([e3ab34e](https://github.com/SEA-AI/seascape/commit/e3ab34e56f4bc06cbc11307b4cc11b367ed1e2f1))
* **sea:** dice a colour sea to 3 px, not 2 ([#648](https://github.com/SEA-AI/seascape/issues/648)) ([9d6c8a8](https://github.com/SEA-AI/seascape/commit/9d6c8a8a93d161e966225168ab6e28c388083b72))
* **sky:** map a photo's light at 4096 px, not its own 8K ([#647](https://github.com/SEA-AI/seascape/issues/647)) ([1554ecd](https://github.com/SEA-AI/seascape/commit/1554ecdd2222a77adde6207a8ba404a267be5bbc))
* **tests:** cut the work CI's slowest tests repeat or waste ([#638](https://github.com/SEA-AI/seascape/issues/638)) ([e4728a9](https://github.com/SEA-AI/seascape/commit/e4728a9ef815942bcbd215a67c9d77978371708d))


### Documentation

* delete the comments that give no reason ([#636](https://github.com/SEA-AI/seascape/issues/636)) ([2fc1bd0](https://github.com/SEA-AI/seascape/commit/2fc1bd0fb68455e281c4d8105e1f6b56555a0b90))
* delete the last comments that give no reason ([#637](https://github.com/SEA-AI/seascape/issues/637)) ([1e89dab](https://github.com/SEA-AI/seascape/commit/1e89dab86b2e60666d65e17de45c4b2eb413fe34))
* keep only the tests with a unique kill ([#603](https://github.com/SEA-AI/seascape/issues/603)) ([0c8c212](https://github.com/SEA-AI/seascape/commit/0c8c212c85e9c457894e5cd476773cbf36c09b8c))
* **publish-artifacts:** drop the registry ([#613](https://github.com/SEA-AI/seascape/issues/613)) ([c3bc876](https://github.com/SEA-AI/seascape/commit/c3bc876fae594c3c0e8377f414422139374629a6))
* **review-pr:** fold stack into architecture, rerun only correctness and tests ([#629](https://github.com/SEA-AI/seascape/issues/629)) ([54ad53d](https://github.com/SEA-AI/seascape/commit/54ad53de9697d19a81b104915f9b6bffd590014f))

## [0.2.0](https://github.com/SEA-AI/seascape/compare/v0.1.0...v0.2.0) (2026-11-17)


### Features

* install Blender with seascape and publish the render server as the serve extra ([90c0476](https://github.com/SEA-AI/seascape/commit/90c0476a39b8a4a55b50424ed593b89338d12afc))
* report the render server's health, pin its image and rotate its logs ([#596](https://github.com/SEA-AI/seascape/issues/596)) ([dff6078](https://github.com/SEA-AI/seascape/commit/dff607826fbc5314b1d16093d73cab6ed47cdbcf))
