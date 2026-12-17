# Run from the repository root with Ruby's standard library.
require "yaml"

errors = []
Dir.glob(".github/workflows/*.{yml,yaml}").each do |path|
  workflow = YAML.safe_load(File.read(path), aliases: true)
  workflow.fetch("jobs").each do |name, job|
    unless workflow.key?("permissions") || job.key?("permissions")
      errors << "#{path} (#{name}) needs explicit token permissions"
    end

    # Reusable workflows use job.uses, actions use step.uses.
    [job, *job.fetch("steps", [])].each do |entry|
      ref = entry["uses"]
      next unless ref
      next if ref.start_with?("./")
      next if ref.match?(/\Adocker:\/\/.+@sha256:[0-9a-f]{64}\z/i)
      next if ref.match?(/\A[^@]+@[0-9a-f]{40}\z/i)

      errors << "#{path} (#{name}) needs an immutable reference for #{ref}"
    end
  end
end
abort errors.join("\n") unless errors.empty?
