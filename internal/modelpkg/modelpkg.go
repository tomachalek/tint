// Package modelpkg implements model packages: single files (".tint") that
// hold everything needed to run a model, so it can be copied, shared and
// archived without the prepared training data.
//
// A package is a plain (uncompressed) tar archive, so standard tools can
// list and unpack it ("tar tvf bard.tint"):
//
//	manifest.json      format version, name, description, model config,
//	                   recommended generation settings, example prompts,
//	                   steering vectors, sha256 of every other member
//	model.ckpt         the weights in the checkpoint format (no optimizer state)
//	tokenizer.json     the BPE tokenizer the model was trained with
//	forms.tsv.gz       optional: lemma -> word forms (RL dictionaries)
//	steer/NAME.json    optional: steering vectors
//	README.md          optional: free text
//
// The weights are not compressed (float32 numbers barely compress); text
// members are gzipped. Packages are meant to be immutable: to change one,
// derive a new package from it ("tint pack -m old.tint ...").
package modelpkg

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"time"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/model"
	"tint/internal/steer"
)

// Ext is the conventional file extension of packages.
const Ext = ".tint"

// FormatVersion is the version written into new manifests.
const FormatVersion = 1

// Member names.
const (
	ManifestFile  = "manifest.json"
	ModelFile     = "model.ckpt"
	TokenizerFile = "tokenizer.json"
	FormsFile     = "forms.tsv.gz"
	ReadmeFile    = "README.md"
	SteerDir      = "steer/"
)

// Manifest describes a package.
type Manifest struct {
	Format      int          `json:"format"`
	Name        string       `json:"name"`
	Description string       `json:"description,omitempty"`
	Created     string       `json:"created"`
	Source      string       `json:"source,omitempty"` // file it was packed from
	Config      model.Config `json:"config"`
	Params      int          `json:"params"`
	Step        int          `json:"step"`
	TokHash     string       `json:"tokenizer_hash"`
	Defaults    Defaults     `json:"defaults"`
	Prompts     []string     `json:"prompts,omitempty"`
	Steer       []SteerInfo  `json:"steer,omitempty"`
	// Files maps member names to their size and sha256 (all but the manifest).
	Files map[string]FileInfo `json:"files"`
}

// Defaults are recommended generation settings; nil fields mean "use the
// program's default". Command-line flags always win.
type Defaults struct {
	Temperature   *float32 `json:"temperature,omitempty"`
	TopK          *int     `json:"top_k,omitempty"`
	RepeatPenalty *float32 `json:"repeat_penalty,omitempty"`
	NoRepeat      *int     `json:"no_repeat,omitempty"`
}

// SteerInfo describes a packaged steering vector (stored as steer/NAME.json).
type SteerInfo struct {
	Name        string  `json:"name"`
	Layer       int     `json:"layer"`
	Alpha       float32 `json:"alpha,omitempty"` // recommended strength
	Description string  `json:"description,omitempty"`
}

// FileInfo is the size and checksum of a member.
type FileInfo struct {
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

// Package is an opened package file. Members are read on demand.
type Package struct {
	Path     string
	Manifest Manifest
}

// IsPackage reports whether path is a package (a tar archive) rather than
// a plain checkpoint, by looking at its contents.
func IsPackage(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	b := make([]byte, 262)
	if _, err := io.ReadFull(f, b); err != nil {
		return false
	}
	return string(b[257:262]) == "ustar"
}

// Open reads the manifest of a package.
func Open(path string) (*Package, error) {
	p := &Package{Path: path}
	b, err := p.ReadFile(ManifestFile)
	if err != nil {
		return nil, fmt.Errorf("modelpkg: %s: %w", path, err)
	}
	if err := json.Unmarshal(b, &p.Manifest); err != nil {
		return nil, fmt.Errorf("modelpkg: %s: bad manifest: %w", path, err)
	}
	if p.Manifest.Format < 1 || p.Manifest.Format > FormatVersion {
		return nil, fmt.Errorf("modelpkg: %s: unsupported format version %d (this program reads up to %d)",
			path, p.Manifest.Format, FormatVersion)
	}
	return p, nil
}

// ErrNoMember is returned when a package lacks a member.
var ErrNoMember = errors.New("no such member")

// open calls fn with a reader positioned at the named member.
func (p *Package) open(name string, fn func(io.Reader) error) error {
	f, err := os.Open(p.Path)
	if err != nil {
		return err
	}
	defer f.Close()
	tr := tar.NewReader(f) // skips member data with Seek: cheap
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return fmt.Errorf("%s: %w", name, ErrNoMember)
		}
		if err != nil {
			return err
		}
		if h.Name == name {
			return fn(tr)
		}
	}
}

// Has reports whether the package contains a member.
func (p *Package) Has(name string) bool {
	_, ok := p.Manifest.Files[name]
	return ok
}

// ReadFile returns the contents of a member (gzipped members are returned
// as stored).
func (p *Package) ReadFile(name string) ([]byte, error) {
	var b []byte
	err := p.open(name, func(r io.Reader) error {
		var err error
		b, err = io.ReadAll(r)
		return err
	})
	return b, err
}

// Model reads the weights.
func (p *Package) Model() (model.Checkpoint, *model.Params, error) {
	var ck model.Checkpoint
	var params *model.Params
	err := p.open(ModelFile, func(r io.Reader) error {
		var err error
		ck, params, _, err = model.Read(r)
		return err
	})
	return ck, params, err
}

// Tokenizer reads the tokenizer.
func (p *Package) Tokenizer() (*bpe.Tokenizer, error) {
	b, err := p.ReadFile(TokenizerFile)
	if err != nil {
		return nil, err
	}
	return bpe.Parse(b)
}

// Forms reads the lemma -> word forms index (ErrNoMember if not packaged).
func (p *Package) Forms() (data.Forms, error) {
	var forms data.Forms
	err := p.open(FormsFile, func(r io.Reader) error {
		gz, err := gzip.NewReader(r)
		if err != nil {
			return err
		}
		forms, err = data.ParseForms(gz)
		return err
	})
	return forms, err
}

// SteerVector reads a packaged steering vector by name.
func (p *Package) SteerVector(name string) (*steer.Vector, error) {
	b, err := p.ReadFile(SteerDir + name + ".json")
	if err != nil {
		var names []string
		for _, s := range p.Manifest.Steer {
			names = append(names, s.Name)
		}
		return nil, fmt.Errorf("steering vector %q is neither a file nor in the package (it has: %s)",
			name, strings.Join(names, ", "))
	}
	v := &steer.Vector{}
	return v, json.Unmarshal(b, v)
}

// SteerInfo returns the manifest entry of a packaged vector.
func (p *Package) SteerInfo(name string) (SteerInfo, bool) {
	for _, s := range p.Manifest.Steer {
		if s.Name == name {
			return s, true
		}
	}
	return SteerInfo{}, false
}

// Verify checks every member against the manifest checksums.
func (p *Package) Verify() error {
	f, err := os.Open(p.Path)
	if err != nil {
		return err
	}
	defer f.Close()
	seen := map[string]bool{}
	tr := tar.NewReader(f)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		if h.Name == ManifestFile {
			continue
		}
		want, ok := p.Manifest.Files[h.Name]
		if !ok {
			return fmt.Errorf("modelpkg: member %s is not in the manifest", h.Name)
		}
		hs := sha256.New()
		n, err := io.Copy(hs, tr)
		if err != nil {
			return err
		}
		if n != want.Size || hex.EncodeToString(hs.Sum(nil)) != want.SHA256 {
			return fmt.Errorf("modelpkg: member %s is damaged (checksum mismatch)", h.Name)
		}
		seen[h.Name] = true
	}
	for name := range p.Manifest.Files {
		if !seen[name] {
			return fmt.Errorf("modelpkg: member %s is missing", name)
		}
	}
	return nil
}

// Contents is what goes into a new package.
type Contents struct {
	Manifest  Manifest // Files, Format, Config, Params, Step and TokHash are filled in by Write
	Ckpt      model.Checkpoint
	Params    *model.Params
	Tokenizer []byte            // tokenizer JSON
	Forms     []byte            // forms.tsv (uncompressed), optional
	Steer     map[string][]byte // name -> vector JSON
	Readme    []byte            // optional
	// Extra holds members copied verbatim from another package.
	Extra map[string][]byte
}

// Write creates a package file (atomically, through a temporary file).
func Write(path string, c Contents) error {
	tok, err := bpe.Parse(c.Tokenizer)
	if err != nil {
		return fmt.Errorf("modelpkg: tokenizer: %w", err)
	}
	ck := c.Ckpt
	if ck.TokHash != "" && ck.TokHash != tok.Hash() {
		return fmt.Errorf("modelpkg: the tokenizer does not match the model")
	}
	ck.TokHash = tok.Hash()
	ck.DataDir = "" // a package does not depend on a data directory

	members := map[string][]byte{}
	var buf bytes.Buffer
	if err := model.Write(&buf, ck, c.Params, nil); err != nil {
		return err
	}
	members[ModelFile] = buf.Bytes()
	members[TokenizerFile] = c.Tokenizer
	if c.Forms != nil {
		var gz bytes.Buffer
		zw, _ := gzip.NewWriterLevel(&gz, gzip.BestCompression)
		zw.Write(c.Forms)
		if err := zw.Close(); err != nil {
			return err
		}
		members[FormsFile] = gz.Bytes()
	}
	if c.Readme != nil {
		members[ReadmeFile] = c.Readme
	}
	for name, b := range c.Extra {
		members[name] = b
	}
	m := c.Manifest
	m.Steer = nil
	steerNames := make([]string, 0, len(c.Steer))
	for name := range c.Steer {
		steerNames = append(steerNames, name)
	}
	sort.Strings(steerNames)
	for _, name := range steerNames {
		b := c.Steer[name]
		v := &steer.Vector{}
		if err := json.Unmarshal(b, v); err != nil {
			return fmt.Errorf("modelpkg: steering vector %s: %w", name, err)
		}
		if len(v.Vec) != ck.Config.Dim || v.Layer < 0 || v.Layer >= ck.Config.Layers {
			return fmt.Errorf("modelpkg: steering vector %s does not fit the model (dim %d, layer %d)", name, len(v.Vec), v.Layer)
		}
		members[SteerDir+name+".json"] = b
		info := SteerInfo{Name: name, Layer: v.Layer}
		for _, s := range c.Manifest.Steer {
			if s.Name == name {
				info.Alpha, info.Description = s.Alpha, s.Description
			}
		}
		m.Steer = append(m.Steer, info)
	}
	m.Format = FormatVersion
	m.Config, m.Params, m.Step, m.TokHash = ck.Config, len(c.Params.All), ck.Step, ck.TokHash
	if m.Created == "" {
		m.Created = time.Now().UTC().Format(time.RFC3339)
	}
	m.Files = map[string]FileInfo{}
	names := make([]string, 0, len(members))
	for name, b := range members {
		sum := sha256.Sum256(b)
		m.Files[name] = FileInfo{Size: int64(len(b)), SHA256: hex.EncodeToString(sum[:])}
		names = append(names, name)
	}
	// small members first, so the manifest and metadata are at the start
	sort.Slice(names, func(i, j int) bool {
		if (names[i] == ModelFile) != (names[j] == ModelFile) {
			return names[j] == ModelFile
		}
		return names[i] < names[j]
	})
	man, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}

	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	fail := func(err error) error {
		f.Close()
		os.Remove(tmp)
		return err
	}
	tw := tar.NewWriter(f)
	mod, _ := time.Parse(time.RFC3339, m.Created)
	add := func(name string, b []byte) error {
		h := &tar.Header{Name: name, Mode: 0o644, Size: int64(len(b)), ModTime: mod, Format: tar.FormatUSTAR}
		if err := tw.WriteHeader(h); err != nil {
			return err
		}
		_, err := tw.Write(b)
		return err
	}
	if err := add(ManifestFile, append(man, '\n')); err != nil {
		return fail(err)
	}
	for _, name := range names {
		if err := add(name, members[name]); err != nil {
			return fail(err)
		}
	}
	if err := tw.Close(); err != nil {
		return fail(err)
	}
	if err := f.Sync(); err != nil {
		return fail(err)
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}

// SteerJSON returns the raw JSON of every packaged steering vector, for
// deriving a new package.
func (p *Package) SteerJSON() (map[string][]byte, error) {
	out := map[string][]byte{}
	for _, s := range p.Manifest.Steer {
		b, err := p.ReadFile(SteerDir + s.Name + ".json")
		if err != nil {
			return nil, err
		}
		out[s.Name] = b
	}
	return out, nil
}

// FormsTSV returns the uncompressed forms index (nil if not packaged).
func (p *Package) FormsTSV() ([]byte, error) {
	if !p.Has(FormsFile) {
		return nil, nil
	}
	var b []byte
	err := p.open(FormsFile, func(r io.Reader) error {
		gz, err := gzip.NewReader(r)
		if err != nil {
			return err
		}
		b, err = io.ReadAll(gz)
		return err
	})
	return b, err
}
